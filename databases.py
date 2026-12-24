"""Read-only access to SQLite, PostgreSQL and MySQL.

Each class opens a connection that the database itself keeps from writing, and
answers three questions: which tables there are, how one is defined, and what a
query returns.  A tool call uses a new connection, so nothing a query changes
in its session outlives it.
"""

from __future__ import annotations

import re
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any
from urllib.parse import unquote, urlsplit

import psycopg
import pymysql
from psycopg.types.string import TextLoader

import config


class DatabaseError(Exception):
    """A query or connection failed; the message comes from the database."""


class SQLite:
    dialect = "SQLite"
    catalog = "sqlite_master"  # where a query can look up table names

    # Everything else (writes, ATTACH, other PRAGMAs, ...) is refused by SQLite itself.
    READ_ACTIONS = {
        sqlite3.SQLITE_SELECT,
        sqlite3.SQLITE_READ,
        sqlite3.SQLITE_FUNCTION,
        sqlite3.SQLITE_RECURSIVE,
    }
    # data_version is used internally by full-text search tables.
    READ_PRAGMAS = {"data_version", "table_info", "table_list"}

    def __init__(self, path: str) -> None:
        self.uri = f"{Path(path).resolve().as_uri()}?mode=ro"

    def _authorize(self, action: int, arg: str | None, *_: Any) -> int:
        allowed = action in self.READ_ACTIONS or (
            action == sqlite3.SQLITE_PRAGMA and arg in self.READ_PRAGMAS
        )
        return sqlite3.SQLITE_OK if allowed else sqlite3.SQLITE_DENY

    @contextmanager
    def connect(self) -> Iterator[sqlite3.Connection]:
        deadline = time.monotonic() + config.QUERY_TIMEOUT_SECONDS
        with _errors(sqlite3.Error):
            conn = sqlite3.connect(self.uri, uri=True)
            try:
                conn.text_factory = lambda raw: raw.decode(errors="replace")
                conn.setlimit(sqlite3.SQLITE_LIMIT_LENGTH, config.MAX_VALUE_BYTES)
                conn.set_authorizer(self._authorize)
                conn.set_progress_handler(lambda: time.monotonic() > deadline, 10_000)
                yield conn
            finally:
                conn.close()

    def tables(self, conn) -> dict[str, str]:
        """Table and view names, each with the quoted form to use in SQL."""
        names = conn.execute(
            "SELECT name FROM pragma_table_list WHERE schema = 'main' "
            "AND type != 'shadow' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        )
        return {name: _quote(name, '"') for (name,) in names}

    def describe(self, conn, name: str, quoted: str) -> str:
        return conn.execute(
            "SELECT sql FROM sqlite_master WHERE name = ?", (name,)
        ).fetchone()[0]

    @contextmanager
    def execute(self, conn, sql: str):
        with _errors(sqlite3.Error):
            yield conn.execute(sql)


class PostgreSQL:
    dialect = "PostgreSQL"
    catalog = "information_schema.tables"

    def __init__(self, url: str) -> None:
        self.url = url

    @contextmanager
    def connect(self) -> Iterator[psycopg.Connection]:
        with _errors(psycopg.Error):
            conn = psycopg.connect(self.url, autocommit=True, connect_timeout=10)
            try:
                conn.read_only = True
                conn.execute(
                    f"SET statement_timeout = {config.QUERY_TIMEOUT_SECONDS * 1000:.0f}"
                )
                # Values as PostgreSQL prints them; Python has no infinite or BC dates.
                for kind in psycopg.postgres.types:
                    for oid in filter(None, (kind.oid, kind.array_oid)):
                        conn.adapters.register_loader(oid, TextLoader)
                yield conn
            finally:
                conn.close()

    def tables(self, conn) -> dict[str, str]:
        rows = conn.execute(
            """
            SELECT CASE WHEN pg_table_is_visible(c.oid) THEN relname
                        ELSE nspname || '.' || relname END,
                   format('%I.%I', nspname, relname)
            FROM pg_class c JOIN pg_namespace n ON n.oid = relnamespace
            WHERE relkind IN ('r', 'p', 'v', 'm', 'f') AND NOT relispartition
              AND nspname <> 'information_schema' AND nspname !~ '^pg_'
              AND has_schema_privilege(n.oid, 'USAGE') AND has_any_column_privilege(c.oid, 'SELECT')
            ORDER BY 1
            """
        )
        return dict(rows.fetchall())

    def describe(self, conn, name: str, quoted: str) -> str:
        columns = conn.execute(
            """
            SELECT quote_ident(attname) || ' ' || format_type(atttypid, atttypmod)
                   || CASE WHEN attnotnull THEN ' NOT NULL' ELSE '' END,
                   concat_ws('; ', col_description(attrelid, attnum),
                             (SELECT 'one of ' || string_agg(quote_literal(enumlabel), ', '
                                                             ORDER BY enumsortorder)
                              FROM pg_enum WHERE enumtypid = atttypid))
            FROM pg_attribute
            WHERE attrelid = %s::regclass AND attnum > 0 AND NOT attisdropped
            ORDER BY attnum
            """,
            (quoted,),
        ).fetchall()
        constraints = conn.execute(
            "SELECT pg_get_constraintdef(oid), '' FROM pg_constraint "
            "WHERE conrelid = %s::regclass AND contype IN ('p', 'u', 'f', 'c') ORDER BY conname",
            (quoted,),
        ).fetchall()
        comment = conn.execute(
            "SELECT obj_description(%s::regclass, 'pg_class')", (quoted,)
        ).fetchone()[0]
        lines = [
            f"  {text},{' -- ' + ' '.join(note.split()) if note else ''}"
            for text, note in columns + constraints
        ]
        heading = f"-- {' '.join(comment.split())}\n" if comment else ""
        return f"{heading}CREATE TABLE {quoted} (\n" + "\n".join(lines) + "\n)"

    @contextmanager
    def execute(self, conn, sql: str):
        # A named cursor runs DECLARE ... CURSOR FOR <sql>, which takes nothing but
        # one SELECT, and fetches rows only as they are needed.
        with _errors(psycopg.Error), conn.transaction(), conn.cursor(name="query") as cursor:
            yield cursor.execute(sql)


class MySQL:
    dialect = "MySQL"
    catalog = "information_schema.tables"

    # After spaces, brackets and comments; /*! ... */ is not a comment but runs.
    STARTS_AS_SELECT = re.compile(
        r"(\s|\(|--\s[^\n]*\n|#[^\n]*\n|/\*(?!!).*?\*/)*(SELECT|WITH)\b", re.I | re.S
    )

    def __init__(self, url: str) -> None:
        try:
            parts = urlsplit(url)
            port = parts.port or 3306
        except ValueError as exc:
            raise DatabaseError(
                f"invalid URL, special characters in the password must be encoded: {exc}"
            ) from None
        self.options = {
            "host": parts.hostname or "localhost",
            "port": port,
            "user": unquote(parts.username or ""),
            "password": unquote(parts.password or ""),
            "database": unquote(parts.path.lstrip("/")),
        }
        if not self.options["database"]:
            raise DatabaseError("the MySQL URL must end with a database name")

    @contextmanager
    def connect(self) -> Iterator[pymysql.Connection]:
        with _errors(pymysql.Error):
            conn = pymysql.connect(
                **self.options,
                charset="utf8mb4",
                conv=pymysql.converters.encoders,  # no decoders: values as MySQL prints them
                cursorclass=pymysql.cursors.SSCursor,  # fetches rows as they are needed
                connect_timeout=10,
                read_timeout=config.QUERY_TIMEOUT_SECONDS + 5,
            )
            try:
                with conn.cursor() as cursor:
                    cursor.execute(
                        "SET SESSION transaction_read_only = 1, "
                        f"SESSION max_execution_time = {config.QUERY_TIMEOUT_SECONDS * 1000:.0f}"
                    )
                yield conn
            finally:
                # close() would first read the rest of a long result, and so would the
                # result object when it is deleted.
                if conn._result:
                    conn._result.unbuffered_active = False
                conn._force_close()

    def tables(self, conn) -> dict[str, str]:
        with conn.cursor() as cursor:
            cursor.execute("SHOW TABLES")
            return {name: _quote(name, "`") for (name,) in cursor.fetchall()}

    def describe(self, conn, name: str, quoted: str) -> str:
        with conn.cursor() as cursor:
            cursor.execute(f"SHOW CREATE TABLE {quoted}")
            return cursor.fetchall()[0][1]

    @contextmanager
    def execute(self, conn, sql: str):
        # The read-only transaction stops changes to data, but not SET GLOBAL, KILL
        # or SELECT ... INTO OUTFILE.
        if not self.STARTS_AS_SELECT.match(sql) or re.search(
            r"\b(OUTFILE|DUMPFILE)\b", sql, re.I
        ):
            raise DatabaseError("only SELECT queries are allowed")
        with _errors(pymysql.Error):
            cursor = conn.cursor()
            cursor.execute(sql)
            yield cursor


Database = SQLite | PostgreSQL | MySQL


def open_database(target: str) -> Database:
    """target: a SQLite file, or a postgresql:// or mysql:// URL.  Raises DatabaseError."""
    scheme = target.partition("://")[0].lower() if "://" in target else ""
    if scheme in ("postgresql", "postgres"):
        database = PostgreSQL(target)
    elif scheme == "mysql":
        database = MySQL(target)
    elif scheme:
        raise DatabaseError(f"unsupported database {scheme}://, use postgresql:// or mysql://")
    elif not Path(target).is_file():
        raise DatabaseError(f"no such file: {target}")
    else:
        database = SQLite(target)
    with database.connect() as conn:  # report a wrong address or password right away
        database.tables(conn)
    return database


def _quote(name: str, mark: str) -> str:
    return mark + name.replace(mark, mark * 2) + mark


@contextmanager
def _errors(kind: type[Exception]):
    try:
        yield
    except (kind, UnicodeError) as exc:
        message = (
            str(exc.args[-1]) if isinstance(exc, pymysql.Error) and exc.args else str(exc)
        )
        if message == "interrupted":
            message = f"query exceeded {config.QUERY_TIMEOUT_SECONDS}s"
        raise DatabaseError(message.strip()) from None
