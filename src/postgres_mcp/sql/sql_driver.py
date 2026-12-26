"""SQL driver adapter for PostgreSQL connections."""

import asyncio
import json
import logging
import os
import re
from contextlib import aclosing
from dataclasses import dataclass
from typing import Any
from typing import AsyncGenerator
from typing import Dict
from typing import List
from typing import Optional
from urllib.parse import urlparse
from urllib.parse import urlunparse

import psycopg
from pglast.ast import SelectStmt
from pglast.parser import parse_sql
from psycopg import sql
from psycopg.adapt import Loader
from psycopg.pq import ExecStatus
from psycopg.rows import dict_row
from psycopg.types.json import set_json_loads
from psycopg_pool import AsyncConnectionPool
from typing_extensions import LiteralString

logger = logging.getLogger(__name__)

# Lines quoting caller SQL go to the SQL-audit logger: entries must land as
# single unwrapped lines, which the rich root handler breaks by wrapping at
# terminal width. The server attaches a plain single-line handler to this
# logger; until one is attached, records propagate to the root handler.
sql_audit_log = logging.getLogger("postgres_mcp.sql_audit")


def _env_int(name: str, default: int) -> int:
    """Read an integer from the environment, falling back to `default` on missing or invalid values."""
    value = os.environ.get(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        logger.warning(f"Invalid value {value!r} for {name}; using default {default}")
        return default


# Caps on the result set a single query may return, enforced while fetching so
# an oversized result cannot be materialized in this process's memory at all.
# Values <= 0 disable the corresponding cap.
MAX_RESULT_ROWS = _env_int("POSTGRES_MCP_MAX_RESULT_ROWS", 5000)
MAX_RESULT_BYTES = _env_int("POSTGRES_MCP_MAX_RESULT_BYTES", 5 * 1024 * 1024)

# Server-side statement timeout applied to read-only queries, so a pathological
# query is also canceled on the database server rather than only abandoned
# client-side. <= 0 disables it.
STATEMENT_TIMEOUT_SECONDS = _env_int("POSTGRES_MCP_STATEMENT_TIMEOUT_SECONDS", 30)

CLIENT_TIMEOUT_GRACE_SECONDS = 5


def client_query_timeout_seconds() -> Optional[int]:
    """Client-side query timeout paired with the server statement_timeout.

    Slightly above the server timeout so the server cancels first — a clean
    QueryCanceled that keeps the pooled connection healthy — leaving the client
    timeout to catch only what the server timeout cannot (e.g. network stalls).
    Returns None (no client timeout) when the server timeout is disabled.
    """
    if STATEMENT_TIMEOUT_SECONDS <= 0:
        return None
    return STATEMENT_TIMEOUT_SECONDS + CLIENT_TIMEOUT_GRACE_SECONDS


@dataclass
class ResultTruncation:
    """Details of a result set cut off by MAX_RESULT_ROWS / MAX_RESULT_BYTES."""

    rows_returned: int
    bytes_returned: int
    max_rows: int
    max_bytes: int


def _should_stream(query: str) -> bool:
    """Whether to fetch with cursor.stream(): a single plain SELECT.

    Streaming keeps an oversized result set out of the client-side libpq
    buffer (execute() would transfer it whole before the first fetch), but
    single-row mode supports neither multiple statements nor statements that
    return no rows, so anything else keeps the fetch-after-execute path.
    """
    try:
        statements = parse_sql(query)
    except Exception:
        return False
    if len(statements) != 1:
        return False
    statement = statements[0].stmt
    return isinstance(statement, SelectStmt) and statement.intoClause is None


def _approx_row_size(cells: Dict[str, Any]) -> int:
    """Approximate the serialized size of a row.

    Sums per-value sizes instead of len(str(cells)) so a huge string value is
    measured without making another full copy of it.
    """
    size = 0
    for key, value in cells.items():
        size += len(key) + 8
        size += len(value) if isinstance(value, str) else len(str(value))
    return size


def _sanitize_for_log(text: str) -> str:
    """Collapse caller SQL to one printable line for logging.

    Control characters are blanked so crafted SQL cannot forge or overwrite
    log entries, and password=... shapes (dblink/FDW connection strings) are
    redacted.
    """
    text = " ".join(text.split())
    text = "".join(ch if ch.isprintable() else " " for ch in text)
    return obfuscate_password(text) or ""


async def _rows_from_cursor(cursor: Any) -> AsyncGenerator[Any, None]:
    """Yield the cursor's remaining rows one at a time.

    fetchmany/fetchall materialize every fetched row as a Python object before
    the caller can apply any cap; one row per step bounds that spike to a
    single row.
    """
    while True:
        row = await cursor.fetchone()
        if row is None:
            return
        yield row


def _invalidates_pool(e: BaseException) -> bool:
    """Whether an error means the connection pool itself is unusable.

    Query-level failures (bad SQL, constraint violations, ...) and statement
    timeouts leave the underlying connections healthy, so the pool must
    survive them. Only connection-level errors (server gone away, broken
    socket, pool timeout/closed — all OperationalError or InterfaceError)
    warrant rebuilding the pool.
    """
    if isinstance(e, psycopg.errors.QueryCanceled):
        # Statement timeout / cancellation: the connection is fine.
        return False
    return isinstance(e, (psycopg.OperationalError, psycopg.InterfaceError))

_HYPOPG_SCHEMA_QUERY = """
SELECT n.nspname
FROM pg_catalog.pg_extension e
JOIN pg_catalog.pg_namespace n ON n.oid = e.extnamespace
WHERE e.extname = 'hypopg'
"""


# psycopg automatically prepares a statement on a connection once it has been executed
# ``prepare_threshold`` times (default 5). ``DISCARD ALL`` in reset_pooled_connection
# deallocates the server-side prepared statements, but psycopg's client-side cache is not
# told, so the next execution fails with InvalidSqlStatementName. Pooled connections are
# reset after every use, so automatic preparation is disabled for them.
POOLED_CONNECTION_KWARGS: dict[str, Any] = {"prepare_threshold": None}

# Restricted mode validates SQL with pglast, which always lexes string literals with
# standard_conforming_strings = on, and then sends the original text to the server. If the
# server session has the setting off (it can be set per database, per role, in postgresql.conf
# or in the connection's startup options), the server treats backslash as an escape character
# inside ordinary '...' literals and can tokenize the text differently from the validator, so
# the statements that run may not be the statements that were validated. Every pooled
# connection therefore has the setting forced on, and restricted-mode execution refuses a
# connection that does not report it on.
STANDARD_CONFORMING_STRINGS = "standard_conforming_strings"
_SET_STANDARD_CONFORMING_STRINGS = "SET standard_conforming_strings = on"


def reports_standard_conforming_strings(conn: Any) -> bool:
    """Return True if the server has reported standard_conforming_strings = on for this connection.

    The server sends the value in a ParameterStatus message at startup and whenever it changes
    (including through SET, RESET and DISCARD ALL), and libpq caches it, so this costs no round
    trip. A missing value (None) counts as off.
    """
    return conn.info.parameter_status(STANDARD_CONFORMING_STRINGS) == "on"


async def _force_standard_conforming_strings(conn: Any) -> None:
    """Set standard_conforming_strings = on for the session and check that the server reports it.

    Must be called with autocommit enabled so the setting is not tied to a transaction that could
    be rolled back.
    """
    await conn.execute(_SET_STANDARD_CONFORMING_STRINGS)
    if not reports_standard_conforming_strings(conn):
        value = conn.info.parameter_status(STANDARD_CONFORMING_STRINGS)
        raise RuntimeError(f"standard_conforming_strings is {value!r} after SET; the connection cannot be used")


# pglast validates the query as Unicode text, and psycopg then encodes that text with the
# connection's client encoding. In some client encodings a non-ASCII character becomes an ASCII
# byte: Python's euc_jp, shift_jis and shift_jis_2004 codecs encode U+00A5 (yen sign) as 0x5C
# (backslash) and U+203E (overline) as 0x7E (tilde), so the server would read a backslash or a
# tilde where the validator saw an ordinary character. The client encoding defaults to the
# database encoding and can also be set per database, per role or in the connection string, so
# every pooled connection has it forced to UTF8 (which encodes every non-ASCII character as
# non-ASCII bytes), and restricted-mode execution refuses a connection that does not report it.
#
# A SQL_ASCII database is the exception. The server does not know its encoding and never converts,
# but with a UTF8 client it rejects any stored text that is not valid UTF-8, so one legacy byte
# would fail the whole query. Its sessions use client_encoding SQL_ASCII instead, which passes bytes
# through unchanged. Queries are sent as UTF-8 bytes (see _execute_with_connection), so the server
# still reads exactly the characters the validator saw, and results are decoded leniently.
CLIENT_ENCODING = "client_encoding"
SERVER_ENCODING = "server_encoding"
_SET_CLIENT_ENCODING = "SET client_encoding = 'UTF8'"
_SET_CLIENT_ENCODING_SQL_ASCII = "SET client_encoding = 'SQL_ASCII'"
_TEXT_TYPES = ("text", "varchar", "bpchar", "name", '"char"')


def _decode_sql_ascii(data: Any) -> str:
    """Decode text of unknown encoding: UTF-8, with bytes that are not valid UTF-8 shown as \\xNN."""
    return bytes(data).decode("utf-8", errors="backslashreplace")


class _SqlAsciiTextLoader(Loader):
    """Load text from a SQL_ASCII session as str. psycopg's own loader returns bytes."""

    def load(self, data: Any) -> str:
        return _decode_sql_ascii(data)


def _load_sql_ascii_json(data: str | bytes) -> Any:
    # A backslash escape would be invalid inside a JSON string, so use U+FFFD here.
    return json.loads(data if isinstance(data, str) else data.decode("utf-8", errors="replace"))


def _sql_ascii_dict_row(cursor: Any) -> Any:
    """dict_row for a SQL_ASCII session, where psycopg would decode column names as strict ASCII."""
    result = cursor.pgresult
    names = [_decode_sql_ascii(result.fname(i) or b"") for i in range(result.nfields)] if result else []
    return lambda values: dict(zip(names, values))


def is_sql_ascii_session(conn: Any) -> bool:
    """Return True if both the database and the client encoding are SQL_ASCII, so nothing is converted."""
    return conn.info.parameter_status(SERVER_ENCODING) == "SQL_ASCII" and conn.info.parameter_status(CLIENT_ENCODING) == "SQL_ASCII"


def reports_utf8_client_encoding(conn: Any) -> bool:
    """Return True if the server has reported client_encoding UTF8 and psycopg encodes with UTF-8.

    Like standard_conforming_strings, the value comes from libpq's ParameterStatus cache, which
    psycopg also uses to choose the codec it encodes queries with, so this costs no round trip.
    """
    return conn.info.parameter_status(CLIENT_ENCODING) == "UTF8" and conn.info.encoding == "utf-8"


def has_safe_client_encoding(conn: Any) -> bool:
    """Return True if the server reads a query as the same characters the validator saw."""
    return reports_utf8_client_encoding(conn) or is_sql_ascii_session(conn)


async def _force_client_encoding(conn: Any) -> None:
    """Set client_encoding to UTF8 (SQL_ASCII for a SQL_ASCII database) and check that it is reported.

    Must be called with autocommit enabled so the setting is not tied to a transaction that could
    be rolled back.
    """
    if conn.info.parameter_status(SERVER_ENCODING) == "SQL_ASCII":
        await conn.execute(_SET_CLIENT_ENCODING_SQL_ASCII)
        applied = is_sql_ascii_session(conn)
    else:
        await conn.execute(_SET_CLIENT_ENCODING)
        applied = reports_utf8_client_encoding(conn)
    if not applied:
        value = conn.info.parameter_status(CLIENT_ENCODING)
        raise RuntimeError(f"client_encoding is {value!r} after SET; the connection cannot be used")


async def configure_pooled_connection(conn: Any) -> None:
    """Prepare a newly opened pooled connection.

    A ``SET`` is used rather than adding ``-c standard_conforming_strings=on`` to the libpq
    ``options`` parameter: an explicit ``options`` value replaces any ``options`` the operator
    supplied through a service file or ``PGOPTIONS`` (libpq only consults those when the parameter
    is absent), and some connection poolers reject or drop startup options. ``DISCARD ALL``
    resets a SET value, so reset_pooled_connection applies it again on every reuse.

    On failure the connection is closed and the error propagates so psycopg_pool discards it.
    """
    try:
        previous_autocommit = conn.autocommit
        await conn.set_autocommit(True)
        try:
            await _force_standard_conforming_strings(conn)
            await _force_client_encoding(conn)
        finally:
            await conn.set_autocommit(previous_autocommit)
        if is_sql_ascii_session(conn):
            for name in _TEXT_TYPES:
                conn.adapters.register_loader(name, _SqlAsciiTextLoader)
            conn.adapters.register_loader(0, _SqlAsciiTextLoader)  # types psycopg does not know, such as enums
            set_json_loads(_load_sql_ascii_json, conn)
    except BaseException:
        await conn.close()
        raise


async def reset_pooled_connection(conn: Any) -> None:
    """Reset session state before a pooled connection is reused.

    ``DISCARD ALL`` cannot run inside a transaction, and psycopg defaults to
    autocommit=False, so this callback temporarily enables autocommit. ``DISCARD ALL``
    returns standard_conforming_strings and client_encoding to the session defaults, so both
    are set again afterwards. Cleanup errors propagate so psycopg_pool discards the connection.
    """
    previous_autocommit = conn.autocommit
    await conn.set_autocommit(True)
    try:
        await conn.execute("DISCARD ALL")
        await _force_standard_conforming_strings(conn)
        await _force_client_encoding(conn)
        result = await conn.execute(_HYPOPG_SCHEMA_QUERY)
        row = await result.fetchone()
        if row:
            schema = row["nspname"] if isinstance(row, dict) else row[0]
            await conn.execute(sql.SQL("SELECT {schema}.hypopg_reset()").format(schema=sql.Identifier(schema)))
    finally:
        await conn.set_autocommit(previous_autocommit)


def obfuscate_password(text: str | None) -> str | None:
    """
    Obfuscate password in any text containing connection information.
    Works on connection URLs, error messages, and other strings.
    """
    if text is None:
        return None

    if not text:
        return text

    # Try first as a proper URL
    try:
        parsed = urlparse(text)
        if parsed.scheme and parsed.netloc and parsed.password:
            # Replace password with asterisks in proper URL
            netloc = parsed.netloc.replace(parsed.password, "****")
            return urlunparse(parsed._replace(netloc=netloc))
    except Exception:
        pass

    # Handle strings that contain connection strings but aren't proper URLs
    # Match postgres://user:password@host:port/dbname pattern
    url_pattern = re.compile(r"(postgres(?:ql)?:\/\/[^:]+:)([^@]+)(@[^\/\s]+)")
    text = re.sub(url_pattern, r"\1****\3", text)

    # Match connection string parameters (password=xxx)
    # This simpler pattern captures password without quotes
    param_pattern = re.compile(r'(password=)([^\s&;"\']+)', re.IGNORECASE)
    text = re.sub(param_pattern, r"\1****", text)

    # Match password in DSN format with single quotes
    dsn_single_quote = re.compile(r"(password\s*=\s*')([^']+)(')", re.IGNORECASE)
    text = re.sub(dsn_single_quote, r"\1****\3", text)

    # Match password in DSN format with double quotes
    dsn_double_quote = re.compile(r'(password\s*=\s*")([^"]+)(")', re.IGNORECASE)
    text = re.sub(dsn_double_quote, r"\1****\3", text)

    return text


class DbConnPool:
    """Database connection manager using psycopg's connection pool."""

    def __init__(self, connection_url: Optional[str] = None):
        self.connection_url = connection_url
        self.pool: AsyncConnectionPool | None = None
        self._is_valid = False
        self._last_error = None
        self._connect_lock = asyncio.Lock()

    async def pool_connect(self, connection_url: Optional[str] = None) -> AsyncConnectionPool:
        """Initialize connection pool with retry logic."""
        # If we already have a valid pool, return it
        if self.pool and self._is_valid:
            return self.pool

        # Serialize pool (re)creation. Without the lock, concurrent callers
        # that each observed an invalid pool would each build an
        # AsyncConnectionPool and assign it to self.pool; every overwritten
        # pool is left open forever — leaking its connections and worker
        # tasks — and callers still holding a pool that a later winner
        # closed fail with "the pool 'pool-N' is closed".
        async with self._connect_lock:
            # Re-check under the lock: another task may have already rebuilt
            # the pool while we were waiting.
            if self.pool and self._is_valid:
                return self.pool

            url = connection_url or self.connection_url
            self.connection_url = url
            if not url:
                self._is_valid = False
                self._last_error = "Database connection URL not provided"
                raise ValueError(self._last_error)

            # Close any existing pool before creating a new one
            await self.close()

            try:
                # Configure connection pool with appropriate settings
                self.pool = AsyncConnectionPool(
                    conninfo=url,
                    min_size=1,
                    max_size=5,
                    open=False,  # Don't connect immediately, let's do it explicitly
                    # Validate connections on checkout so ones broken while
                    # idle (server restart, idle timeout) are discarded and
                    # replaced instead of surfacing as query errors.
                    check=AsyncConnectionPool.check_connection,
                    configure=configure_pooled_connection,
                    reset=reset_pooled_connection,
                    kwargs=dict(POOLED_CONNECTION_KWARGS),
                )

                # Open the pool explicitly
                await self.pool.open()

                # Test the connection pool by executing a simple query
                async with self.pool.connection() as conn:
                    async with conn.cursor() as cursor:
                        await cursor.execute("SELECT 1")

                self._is_valid = True
                self._last_error = None
                return self.pool
            except Exception as e:
                self._is_valid = False
                self._last_error = str(e)

                # Clean up failed pool
                await self.close()

                raise ValueError(f"Connection attempt failed: {obfuscate_password(str(e))}") from e

    async def close(self) -> None:
        """Close the connection pool."""
        if self.pool:
            try:
                # Close the pool
                await self.pool.close()
            except Exception as e:
                logger.warning(f"Error closing connection pool: {e}")
            finally:
                self.pool = None
                self._is_valid = False

    @property
    def is_valid(self) -> bool:
        """Check if the connection pool is valid."""
        return self._is_valid

    @property
    def last_error(self) -> Optional[str]:
        """Get the last error message."""
        return self._last_error


class SqlDriver:
    """Adapter class that wraps a PostgreSQL connection with the interface expected by DTA."""

    @dataclass
    class RowResult:
        """Simple class to match the Griptape RowResult interface."""

        cells: Dict[str, Any]

    # Set when the most recent execute_query() hit a result-set cap.
    last_truncation: Optional[ResultTruncation] = None

    def __init__(
        self,
        conn: Any = None,
        engine_url: str | None = None,
    ):
        """
        Initialize with a PostgreSQL connection or pool.

        Args:
            conn: PostgreSQL connection object or pool
            engine_url: Connection URL string as an alternative to providing a connection
        """
        if conn:
            self.conn = conn
            # Check if this is a connection pool
            self.is_pool = isinstance(conn, DbConnPool)
        elif engine_url:
            # Don't connect here since we need async connection
            self.engine_url = engine_url
            self.conn = None
            self.is_pool = False
        else:
            raise ValueError("Either conn or engine_url must be provided")

    def connect(self):
        if self.conn is not None:
            return self.conn
        if self.engine_url:
            self.conn = DbConnPool(self.engine_url)
            self.is_pool = True
            return self.conn
        else:
            raise ValueError("Connection not established. Either conn or engine_url must be provided")

    async def execute_query(
        self,
        query: LiteralString,
        params: list[Any] | None = None,
        force_readonly: bool = False,
    ) -> Optional[List[RowResult]]:
        """
        Execute a query and return results.

        Args:
            query: SQL query to execute
            params: Query parameters
            force_readonly: Whether to enforce read-only mode

        Returns:
            List of RowResult objects or None on error. If the result set hit
            a cap, the returned rows are the prefix that fit and
            `self.last_truncation` describes the truncation.
        """
        self.last_truncation = None
        try:
            if self.conn is None:
                self.connect()
                if self.conn is None:
                    raise ValueError("Connection not established")

            # Handle connection pool vs direct connection
            if self.is_pool:
                # For pools, get a connection from the pool
                pool = await self.conn.pool_connect()
                async with pool.connection() as connection:
                    return await self._execute_with_connection(connection, query, params, force_readonly=force_readonly)
            else:
                # Direct connection approach
                return await self._execute_with_connection(self.conn, query, params, force_readonly=force_readonly)
        except Exception as e:
            # Mark pool as invalid only on connection-level errors. Doing it
            # for every exception meant any bad SQL statement poisoned the
            # shared pool, and the next call tore it down and built a new
            # one — the pool churn and "the pool 'pool-N' is closed" errors
            # of issue #98.
            if self.conn and self.is_pool:
                if _invalidates_pool(e):
                    self.conn._is_valid = False  # type: ignore
                    self.conn._last_error = str(e)  # type: ignore
            elif self.conn and not self.is_pool:
                self.conn = None

            raise e

    async def _execute_with_connection(self, connection, query, params, force_readonly) -> Optional[List[RowResult]]:
        """Execute query with the given connection."""
        transaction_started = False
        if force_readonly and not (reports_standard_conforming_strings(connection) and has_safe_client_encoding(connection)):
            # force_readonly is how SafeSqlDriver (restricted mode) executes validated SQL. Its
            # validation is only meaningful if the server reads the same characters as pglast and
            # tokenizes them the same way, which requires client_encoding UTF8 (or a
            # SQL_ASCII session) and standard_conforming_strings = on. Fail closed otherwise.
            scs = connection.info.parameter_status(STANDARD_CONFORMING_STRINGS)
            encoding = connection.info.parameter_status(CLIENT_ENCODING)
            raise ValueError(
                f"Refusing to run a read-only query: the connection reports standard_conforming_strings={scs!r} "
                f"and client_encoding={encoding!r}, but restricted mode requires 'on' and 'UTF8'."
            )
        # With SQL_ASCII psycopg would encode the text as strict ASCII; send UTF-8 bytes instead.
        sql_ascii = is_sql_ascii_session(connection)
        statement = query.encode("utf-8") if sql_ascii and isinstance(query, str) else query
        try:
            async with connection.cursor(row_factory=_sql_ascii_dict_row if sql_ascii else dict_row) as cursor:
                # Start read-only transaction
                if force_readonly:
                    await cursor.execute("BEGIN TRANSACTION READ ONLY")
                    transaction_started = True
                    if STATEMENT_TIMEOUT_SECONDS > 0:
                        # Cancel long queries on the server too: a client-side
                        # timeout (SafeSqlDriver's asyncio.timeout) only stops
                        # waiting and leaves the query running on the database.
                        # set_config(..., is_local=true) scopes it to this
                        # transaction, so pooled connections are not affected.
                        await cursor.execute(
                            "SELECT set_config('statement_timeout', %s, true)",
                            [f"{STATEMENT_TIMEOUT_SECONDS}s"],
                        )

                row_iter: AsyncGenerator[Any, None]
                if force_readonly and _should_stream(query):
                    # Stream single SELECT statements row-by-row so an
                    # oversized result set is never fully buffered in this
                    # process, neither as Python objects nor in the libpq
                    # result buffer. Terminating the iteration early (a cap
                    # hit) cancels the query server-side (psycopg >= 3.2).
                    # Read-only transactions only: a cancel aborts the
                    # transaction, which would silently roll back the write of
                    # a data-modifying CTE (WITH d AS (DELETE ...) SELECT ...)
                    # while still returning its truncated rows.
                    row_iter = cursor.stream(statement, params)
                else:
                    if params:
                        await cursor.execute(statement, params)
                    else:
                        await cursor.execute(statement)

                    # For multiple statements, move to the last statement's results
                    while cursor.nextset():
                        pass

                    # cursor.description would decode the column names as strict ASCII in a SQL_ASCII session
                    if sql_ascii:
                        has_rows = cursor.pgresult is not None and cursor.pgresult.status == ExecStatus.TUPLES_OK
                    else:
                        has_rows = cursor.description is not None

                    if not has_rows:  # No results (like DDL statements)
                        if not force_readonly:
                            await cursor.execute("COMMIT")
                        elif transaction_started:
                            await cursor.execute("ROLLBACK")
                            transaction_started = False
                        return None

                    row_iter = _rows_from_cursor(cursor)

                # Consume one row at a time and stop at the caps so a single
                # oversized result set cannot exhaust this process's memory:
                # at most one over-cap row is ever materialized, and the row
                # that would cross a cap is dropped rather than returned.
                max_rows = MAX_RESULT_ROWS
                max_bytes = MAX_RESULT_BYTES
                results: List[SqlDriver.RowResult] = []
                bytes_fetched = 0
                truncated = False
                async with aclosing(row_iter) as rows:
                    async for row in rows:
                        if max_rows > 0 and len(results) >= max_rows:
                            truncated = True
                            break
                        cells = dict(row)
                        if max_bytes > 0:
                            size = _approx_row_size(cells)
                            if bytes_fetched + size > max_bytes:
                                truncated = True
                                break
                            bytes_fetched += size
                        results.append(SqlDriver.RowResult(cells=cells))

                if truncated:
                    self.last_truncation = ResultTruncation(
                        rows_returned=len(results),
                        bytes_returned=bytes_fetched,
                        max_rows=max_rows,
                        max_bytes=max_bytes,
                    )
                    sql_audit_log.warning(
                        f"Query result truncated at {len(results)} rows / ~{bytes_fetched} bytes "
                        f"(caps: {max_rows} rows, {max_bytes} bytes): {_sanitize_for_log(query)[:100]}"
                    )

                # End the transaction appropriately
                if not force_readonly:
                    await cursor.execute("COMMIT")
                elif transaction_started:
                    await cursor.execute("ROLLBACK")
                    transaction_started = False

                return results

        except Exception as e:
            # Try to roll back the transaction if it's still active
            if transaction_started:
                try:
                    await connection.rollback()
                except Exception as rollback_error:
                    logger.error(f"Error rolling back transaction: {rollback_error}")

            logger.error(f"Error executing query ({query}): {e}")
            raise e
