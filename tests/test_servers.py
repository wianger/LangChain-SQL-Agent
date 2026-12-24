"""PostgreSQL and MySQL, on real servers whose accounts may create databases.

TEST_POSTGRES_URL=postgresql://... TEST_MYSQL_URL=mysql://... pytest
Every test creates tables starting with "agent_test" and drops them again.
"""

import os

import psycopg
import pymysql
import pytest

import config
import databases
import sql_agent

POSTGRES = os.environ.get("TEST_POSTGRES_URL")
MYSQL = os.environ.get("TEST_MYSQL_URL")
postgres = pytest.mark.skipif(not POSTGRES, reason="TEST_POSTGRES_URL is not set")
mysql = pytest.mark.skipif(not MYSQL, reason="TEST_MYSQL_URL is not set")

DROP_POSTGRES = """
DROP SCHEMA IF EXISTS agent_test_sales CASCADE;
DROP TABLE IF EXISTS "agent_test Order%", agent_test_users CASCADE;
DROP TYPE IF EXISTS agent_test_state;
DROP FUNCTION IF EXISTS agent_test_write();
"""
CREATE_POSTGRES = """
CREATE TYPE agent_test_state AS ENUM ('paid', 'refunded');
CREATE TABLE agent_test_users (id int PRIMARY KEY, name text NOT NULL);
COMMENT ON TABLE agent_test_users IS 'registered users';
COMMENT ON COLUMN agent_test_users.name IS 'display name';
INSERT INTO agent_test_users VALUES (1, '王芳'), (2, 'Bob 100%');
CREATE TABLE "agent_test Order%" (
    id int PRIMARY KEY, user_id int REFERENCES agent_test_users,
    state agent_test_state, due timestamptz, extra jsonb);
INSERT INTO "agent_test Order%" VALUES (1, 1, 'paid', 'infinity', '{"a": true}');
CREATE SCHEMA agent_test_sales;
CREATE TABLE agent_test_sales.targets (amount numeric(10, 2));
INSERT INTO agent_test_sales.targets VALUES (12.50);
CREATE FUNCTION agent_test_write() RETURNS int LANGUAGE sql VOLATILE
    AS 'DELETE FROM agent_test_users; SELECT 1';
"""


def tools(url):
    schema, query = sql_agent._build_tools(databases.open_database(url))
    return (lambda *t: schema.invoke({"tables": list(t) or None})), (
        lambda sql: query.invoke({"query": sql})
    )


@pytest.fixture
def pg():
    with psycopg.connect(POSTGRES, autocommit=True) as conn:
        conn.execute(DROP_POSTGRES)
        conn.execute(CREATE_POSTGRES)
        yield conn
        conn.execute(DROP_POSTGRES)


@postgres
def test_postgres_schema(pg):
    schema, _ = tools(POSTGRES)
    text = schema()
    assert "agent_test_sales.targets" in text and "amount numeric(10,2)" in text
    text = schema("agent_test_users", "agent_test Order%")
    assert "-- registered users" in text and "name text NOT NULL, -- display name" in text
    assert "one of 'paid', 'refunded'" in text and "FOREIGN KEY (user_id)" in text
    assert "1 | 王芳" in text and '1 | 1 | paid | infinity | {"a": true}' in text
    assert "no table 'nope'" in schema("nope")


@postgres
@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM agent_test_users",
        "WITH d AS (DELETE FROM agent_test_users RETURNING 1) SELECT * FROM d",
        "SELECT agent_test_write()",
        "SELECT set_config('transaction_read_only', 'off', true), agent_test_write()",
        "SELECT 1; DELETE FROM agent_test_users",
        "SELECT 1; COMMIT; DELETE FROM agent_test_users",
        "SET TRANSACTION READ WRITE",
        "DO $$ BEGIN DELETE FROM agent_test_users; END $$",
        "COPY agent_test_users TO PROGRAM 'cat'",
        "SELECT * INTO agent_test_copy FROM agent_test_users",
        "DROP TABLE agent_test_users",
    ],
)
def test_postgres_only_reads(pg, sql):
    assert tools(POSTGRES)[1](sql).startswith("Error")
    assert pg.execute("SELECT count(*) FROM agent_test_users").fetchone() == (2,)


@postgres
def test_postgres_query(pg, monkeypatch):
    _, query = tools(POSTGRES)
    assert (
        query("SELECT name FROM agent_test_users WHERE name LIKE '%\\%';") == "name\nBob 100%"
    )
    assert query("SELECT 1 AS a WHERE false") == sql_agent.NO_ROWS
    values = (
        "'24:00'::time, '0044-03-15 BC'::date, ARRAY['infinity'::date], true, '\\x00ff'::bytea"
    )
    assert query(f"SELECT {values}").endswith(
        "\n24:00:00 | 0044-03-15 BC | {infinity} | t | \\x00ff"
    )
    assert 'column "nope" does not exist' in query("SELECT nope FROM agent_test_users")
    assert sql_agent.CUT_NOTICE in query("SELECT generate_series(1, 100000000)")
    monkeypatch.setattr(config, "QUERY_TIMEOUT_SECONDS", 0.3)
    assert "timeout" in query("SELECT pg_sleep(5)")


@pytest.fixture
def my():
    options = databases.MySQL(MYSQL).options
    conn = pymysql.connect(**options, autocommit=True)
    cursor = conn.cursor()

    def drop():
        cursor.execute("DROP VIEW IF EXISTS agent_test_broken")
        cursor.execute(
            "DROP TABLE IF EXISTS `agent_test Order%`, agent_test_users, agent_test_gone"
        )

    drop()
    cursor.execute(
        "CREATE TABLE agent_test_users (id int PRIMARY KEY, name varchar(50) COMMENT 'display name')"
    )
    cursor.execute("INSERT INTO agent_test_users VALUES (1, '王芳'), (2, 'Bob 100%')")
    cursor.execute(
        "CREATE TABLE `agent_test Order%` (id int, state enum('paid', 'refunded'), extra json)"
    )
    cursor.execute("""INSERT INTO `agent_test Order%` VALUES (1, 'paid', '{"a": true}')""")
    cursor.execute("CREATE TABLE agent_test_gone (id int)")
    cursor.execute("CREATE VIEW agent_test_broken AS SELECT id FROM agent_test_gone")
    cursor.execute("DROP TABLE agent_test_gone")
    yield cursor
    drop()
    conn.close()


@mysql
def test_mysql_schema(my):
    schema, _ = tools(MYSQL)
    text = schema()
    assert "COMMENT 'display name'" in text and "enum('paid','refunded')" in text
    assert "1 | 王芳" in text and '1 | paid | {"a": true}' in text
    assert "agent_test_broken" in text and "references invalid table" in text


@mysql
@pytest.mark.parametrize(
    "sql",
    [
        "DELETE FROM agent_test_users",
        "WITH d AS (SELECT 1 AS id) DELETE FROM agent_test_users WHERE id IN (SELECT id FROM d)",
        "SELECT 1; DELETE FROM agent_test_users",
        "SET SESSION transaction_read_only = 0",
        "SET GLOBAL max_connections = 77",
        "/*!50000 DELETE FROM agent_test_users */",
        "/* SELECT */ DELETE FROM agent_test_users",
        "SELECT * FROM agent_test_users INTO OUTFILE '/tmp/agent_test_out'",
        "SELECT * FROM agent_test_users /*! INTO/**/OUTFILE '/tmp/agent_test_out' */",
        "DROP TABLE agent_test_users",
    ],
)
def test_mysql_only_reads(my, sql):
    assert tools(MYSQL)[1](sql).startswith("Error")
    my.execute("SELECT count(*), @@global.max_connections = 77 FROM agent_test_users")
    assert my.fetchall() == ((2, 0),)
    assert not os.path.exists("/tmp/agent_test_out")


@mysql
def test_mysql_query(my, monkeypatch):
    _, query = tools(MYSQL)
    commented = "-- who has a percent sign\n/* x */ (SELECT name FROM agent_test_users WHERE name LIKE '%\\%')"
    assert query(commented) == "name\nBob 100%"
    values = "time('08:05:00') AS a, time('838:59:59') AS b, 1.50 AS c, NULL AS d"
    assert query(f"SELECT {values}") == "a | b | c | d\n08:05:00 | 838:59:59 | 1.50 | None"
    assert query("SELECT 1 AS a FROM agent_test_users WHERE false") == sql_agent.NO_ROWS
    assert "surrogates not allowed" in query("SELECT '\ud800'")
    assert "Unknown column 'nope'" in query("SELECT nope FROM agent_test_users")
    numbers = "WITH RECURSIVE n (i) AS (SELECT 1 UNION ALL SELECT i + 1 FROM n WHERE i < 1000)"
    assert sql_agent.CUT_NOTICE in query(f"{numbers} SELECT i, repeat('x', 100) FROM n")
    monkeypatch.setattr(config, "QUERY_TIMEOUT_SECONDS", 0.3)
    # NO_BNL: nested loops, which need no temporary files.
    slow = f"{numbers} SELECT /*+ NO_BNL() */ sum(a.i * b.i * c.i) FROM n a, n b, n c"
    assert "maximum statement execution time" in query(slow)
