"""Parity corpus: compiler, router, and sql_meta must agree on commented SQL.

Each sample carries one real bind placeholder (``{p}``) in live code and decoy
placeholders (``{d}``) inside comments and literals. The compiler must bind
exactly the real one, the router must pick the right target, and ``sql_meta``
must report the right operation and table.
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import pytest

from atla import compile_expr, raw_sql
from atla.adapter.base import DBAdapter, IsolationLevel
from atla.adapter.routing import RoutingAdapter
from atla.dialect import (
    CockroachDialect,
    Dialect,
    MySQLDialect,
    PostgresDialect,
    SQLiteDialect,
    TiDBDialect,
)
from atla.observability.sql_meta import extract_sql_meta

PG = PostgresDialect()
CRDB = CockroachDialect()
MY = MySQLDialect()
TIDB = TiDBDialect()
LITE = SQLiteDialect()


@dataclass(frozen=True)
class CommentSample:
    name: str
    dialect: Dialect
    template: str
    op: str
    primary: bool
    table: str | None = "t"

    @property
    def sql(self) -> str:
        return self.template.format(
            p=self.dialect.placeholder(1),
            d=self.dialect.placeholder(2),
        )


COMMENT_PARITY_CORPUS: tuple[CommentSample, ...] = (
    CommentSample(
        "postgres_nested_block_before_update",
        PG,
        "/* outer /* inner {d} */ still comment {d} */ UPDATE t SET a = {p}",
        "UPDATE",
        True,
    ),
    CommentSample(
        "postgres_nested_block_update_returning",
        PG,
        "/* outer /* inner */ still comment {d} */ UPDATE t SET a = {p} RETURNING a",
        "UPDATE",
        True,
    ),
    CommentSample(
        "cockroach_nested_block_before_delete",
        CRDB,
        "/* a /* b /* c */ {d} */ */ DELETE FROM t WHERE id = {p} RETURNING id",
        "DELETE",
        True,
    ),
    CommentSample(
        "postgres_plain_block_before_update",
        PG,
        "/* c {d} */ UPDATE t SET a = {p}",
        "UPDATE",
        True,
    ),
    CommentSample(
        "postgres_line_comment_before_insert",
        PG,
        "-- write {d}\nINSERT INTO t (a) VALUES ({p}) RETURNING a",
        "INSERT",
        True,
    ),
    CommentSample(
        "postgres_cr_ends_line_comment",
        PG,
        "-- write {d}\rUPDATE t SET a = {p} RETURNING a",
        "UPDATE",
        True,
    ),
    CommentSample(
        "postgres_string_with_comment_tokens",
        PG,
        "SELECT '/* not a comment {d} */ -- still string' FROM t WHERE a = {p}",
        "SELECT",
        False,
    ),
    CommentSample(
        "postgres_dollar_quote_with_comment_tokens",
        PG,
        "SELECT $tag$ -- {d} /* $tag$ FROM t WHERE a = {p}",
        "SELECT",
        False,
    ),
    CommentSample(
        "postgres_escape_string_hides_comment",
        PG,
        r"SELECT E'it\' -- {d}' FROM t WHERE a = {p}",
        "SELECT",
        False,
    ),
    CommentSample(
        "postgres_array_subscript_is_code",
        PG,
        "SELECT arr[{p}] FROM t -- {d}",
        "SELECT",
        False,
    ),
    CommentSample(
        "postgres_hash_is_operator",
        PG,
        "SELECT a # {p} FROM t -- {d}",
        "SELECT",
        False,
    ),
    CommentSample(
        "postgres_comment_inside_lock_clause",
        PG,
        "SELECT a FROM t WHERE a = {p} FOR /* lock {d} */ UPDATE",
        "SELECT",
        True,
    ),
    CommentSample(
        "postgres_select_after_nested_comment",
        PG,
        "/* outer /* inner */ still {d} */ SELECT a FROM t WHERE a = {p}",
        "SELECT",
        False,
    ),
    CommentSample(
        "mysql_hash_comment_before_update",
        MY,
        "# leading hash comment {d}\nUPDATE t SET a = {p}",
        "UPDATE",
        True,
    ),
    CommentSample(
        "mysql_hash_and_block_before_delete",
        MY,
        "# h {d}\n/* block {d} */ DELETE FROM t WHERE id = {p}",
        "DELETE",
        True,
    ),
    CommentSample(
        "tidb_hash_comment_before_insert",
        TIDB,
        "# tidb {d}\nINSERT INTO t (a) VALUES ({p})",
        "INSERT",
        True,
    ),
    CommentSample(
        "mysql_double_dash_without_space_is_code",
        MY,
        "SELECT 1--{p} FROM t -- {d}",
        "SELECT",
        False,
    ),
    CommentSample(
        "mysql_string_with_hash_and_dashes",
        MY,
        "SELECT 'foo # bar -- baz {d}' FROM t WHERE a = {p}",
        "SELECT",
        False,
    ),
    CommentSample(
        "mysql_backslash_quote_hides_comment",
        MY,
        r"SELECT 'it\' -- not comment {d}' FROM t WHERE a = {p}",
        "SELECT",
        False,
    ),
    CommentSample(
        "mysql_backtick_identifier_with_comment_tokens",
        MY,
        "SELECT `a#b-- {d}` FROM t WHERE a = {p}",
        "SELECT",
        False,
    ),
    CommentSample(
        "sqlite_line_comment_before_select",
        LITE,
        "-- c {d}\nSELECT * FROM t WHERE a = {p}",
        "SELECT",
        False,
    ),
    CommentSample(
        "sqlite_bracket_identifier_with_comment_tokens",
        LITE,
        "SELECT [a--b {d}] FROM t WHERE a = {p}",
        "SELECT",
        False,
    ),
    CommentSample(
        "sqlite_block_comment_is_not_nested",
        LITE,
        "/* a /* b {d} */ UPDATE t SET a = {p} RETURNING a",
        "UPDATE",
        True,
    ),
)


class _RecordingAdapter:
    def __init__(self, dialect: Dialect) -> None:
        self.dialect = dialect
        self.calls: list[str] = []

    async def fetch_all(self, sql: str, params: Sequence[Any] = ()) -> Sequence[Sequence[Any]]:
        self.calls.append(sql)
        return [(1,)]

    async def fetch_one(self, sql: str, params: Sequence[Any] = ()) -> Sequence[Any] | None:
        self.calls.append(sql)
        return (1,)

    async def fetch_val(self, sql: str, params: Sequence[Any] = ()) -> Any:
        self.calls.append(sql)
        return 1

    async def execute(self, sql: str, params: Sequence[Any] = ()) -> int:
        self.calls.append(sql)
        return 1

    async def execute_many(self, sql: str, params_seq: Sequence[Sequence[Any]]) -> None:
        self.calls.append(sql)

    @asynccontextmanager
    async def transaction(
        self,
        *,
        isolation: IsolationLevel | None = None,
        readonly: bool = False,
        deferrable: bool = False,
    ) -> AsyncGenerator[DBAdapter]:
        yield self


@pytest.mark.parametrize("sample", COMMENT_PARITY_CORPUS, ids=lambda s: s.name)
async def test_comment_parity_corpus(sample: CommentSample) -> None:
    sql = sample.sql

    compiled, params = compile_expr(sample.dialect, raw_sql(sql, 1))
    assert (compiled, params) == (sql, [1])

    primary = _RecordingAdapter(sample.dialect)
    replica = _RecordingAdapter(sample.dialect)
    await RoutingAdapter(primary, [replica]).fetch_all(sql)
    assert primary.calls == ([sql] if sample.primary else [])
    assert replica.calls == ([] if sample.primary else [sql])

    assert extract_sql_meta(sql, sample.dialect) == (sample.op, sample.table)
