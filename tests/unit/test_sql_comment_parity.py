"""Parity corpus: compiler, router, and sql_meta must agree on commented SQL.

Guards against split comment scanners drifting apart (nested Postgres block
comments, MySQL ``#`` / ``--`` rules, quoted comment tokens, writes via
``fetch_*`` such as ``UPDATE … RETURNING``).
"""

from __future__ import annotations

from collections.abc import AsyncGenerator, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass
from typing import Any

import pytest

from atla.adapter.base import IsolationLevel
from atla.adapter.routing import RoutingAdapter
from atla.dialect import Dialect, MySQLDialect, PostgresDialect, SQLiteDialect
from atla.observability.sql_meta import extract_sql_meta
from atla.sql_scan import first_code_keyword


@dataclass(frozen=True)
class CommentSample:
    name: str
    dialect: Dialect
    sql: str
    expected_op: str
    expected_write: bool
    expected_collection: str | None = None


class _RecordingAdapter:
    def __init__(self, name: str, dialect: Dialect) -> None:
        self.name = name
        self.dialect = dialect
        self.calls: list[tuple[str, str]] = []

    async def fetch_all(self, sql: str, params: Sequence[Any] = ()) -> Sequence[Sequence[Any]]:
        self.calls.append(("fetch_all", sql))
        return [(1,)]

    async def fetch_one(self, sql: str, params: Sequence[Any] = ()) -> Sequence[Any] | None:
        self.calls.append(("fetch_one", sql))
        return (1,)

    async def fetch_val(self, sql: str, params: Sequence[Any] = ()) -> Any:
        self.calls.append(("fetch_val", sql))
        return 1

    async def execute(self, sql: str, params: Sequence[Any] = ()) -> int:
        self.calls.append(("execute", sql))
        return 1

    async def execute_many(self, sql: str, params_seq: Sequence[Sequence[Any]]) -> None:
        self.calls.append(("execute_many", sql))

    @asynccontextmanager
    async def transaction(
        self,
        *,
        isolation: IsolationLevel | None = None,
        readonly: bool = False,
        deferrable: bool = False,
    ) -> AsyncGenerator[_RecordingAdapter]:
        _ = isolation, readonly, deferrable
        yield self


# Single shared corpus — every consumer must classify these the same way.
COMMENT_PARITY_CORPUS: tuple[CommentSample, ...] = (
    CommentSample(
        name="postgres_nested_block_before_update",
        dialect=PostgresDialect(),
        sql="/* outer /* inner */ still comment */ UPDATE t SET a=1",
        expected_op="UPDATE",
        expected_write=True,
        expected_collection="t",
    ),
    CommentSample(
        name="postgres_nested_block_update_returning",
        dialect=PostgresDialect(),
        sql="/* outer /* inner */ still comment */ UPDATE t SET a=1 RETURNING a",
        expected_op="UPDATE",
        expected_write=True,
        expected_collection="t",
    ),
    CommentSample(
        name="postgres_plain_block_before_update",
        dialect=PostgresDialect(),
        sql="/* c */ UPDATE t SET a=1",
        expected_op="UPDATE",
        expected_write=True,
        expected_collection="t",
    ),
    CommentSample(
        name="postgres_line_comment_before_insert",
        dialect=PostgresDialect(),
        sql="-- write\nINSERT INTO t (a) VALUES (1) RETURNING a",
        expected_op="INSERT",
        expected_write=True,
        expected_collection="t",
    ),
    CommentSample(
        name="postgres_string_with_comment_tokens",
        dialect=PostgresDialect(),
        sql="SELECT '/* not a comment */ -- still string' FROM t",
        expected_op="SELECT",
        expected_write=False,
        expected_collection="t",
    ),
    CommentSample(
        name="postgres_select_after_nested_comment",
        dialect=PostgresDialect(),
        sql="/* outer /* inner */ still */ SELECT a FROM t",
        expected_op="SELECT",
        expected_write=False,
        expected_collection="t",
    ),
    CommentSample(
        name="mysql_hash_comment_before_update",
        dialect=MySQLDialect(),
        sql="# leading hash comment\nUPDATE t SET a=1",
        expected_op="UPDATE",
        expected_write=True,
        expected_collection="t",
    ),
    CommentSample(
        name="mysql_hash_and_block_before_delete",
        dialect=MySQLDialect(),
        sql="# h\n/* block */ DELETE FROM t WHERE id=1",
        expected_op="DELETE",
        expected_write=True,
        expected_collection="t",
    ),
    CommentSample(
        name="mysql_string_with_hash_and_dashes",
        dialect=MySQLDialect(),
        sql="SELECT 'foo # bar -- baz' FROM t",
        expected_op="SELECT",
        expected_write=False,
        expected_collection="t",
    ),
    CommentSample(
        name="mysql_backslash_quote_hides_comment",
        dialect=MySQLDialect(),
        sql=r"SELECT 'it\' -- not comment' FROM t",
        expected_op="SELECT",
        expected_write=False,
        expected_collection="t",
    ),
    CommentSample(
        name="sqlite_line_comment_before_select",
        dialect=SQLiteDialect(),
        sql="-- c\nSELECT * FROM t",
        expected_op="SELECT",
        expected_write=False,
        expected_collection="t",
    ),
)


@pytest.mark.parametrize(
    "sample",
    COMMENT_PARITY_CORPUS,
    ids=[s.name for s in COMMENT_PARITY_CORPUS],
)
@pytest.mark.asyncio
async def test_comment_parity_corpus(sample: CommentSample) -> None:
    op, collection = extract_sql_meta(sample.sql, sample.dialect)
    assert op == sample.expected_op, f"sql_meta op for {sample.name}"
    if sample.expected_collection is not None:
        assert collection == sample.expected_collection, f"sql_meta table for {sample.name}"

    primary = _RecordingAdapter("primary", sample.dialect)
    replica = _RecordingAdapter("replica", sample.dialect)
    router = RoutingAdapter(primary, [replica])
    await router.fetch_all(sample.sql)
    hit_primary = bool(primary.calls)
    assert hit_primary is sample.expected_write, f"router target for {sample.name}"
    assert bool(replica.calls) is (not sample.expected_write)

    keyword = first_code_keyword(sample.sql, sample.dialect)
    assert keyword == sample.expected_op, f"compiler/scanner first keyword for {sample.name}"


@pytest.mark.asyncio
async def test_nested_block_comment_update_returning_hits_primary() -> None:
    """Regression: nested ``/* … /* … */ … */`` before a write must not land on a replica."""
    sql = "/* outer /* inner */ still comment */ UPDATE t SET a=1 RETURNING a"
    primary = _RecordingAdapter("primary", PostgresDialect())
    replica = _RecordingAdapter("replica", PostgresDialect())
    router = RoutingAdapter(primary, [replica])
    await router.fetch_all(sql)
    assert primary.calls == [("fetch_all", sql)]
    assert replica.calls == []


def test_parity_corpus_includes_nested_block_regression() -> None:
    """Ensure the corpus itself encodes the weed that grew after piecemeal patches."""
    names = {s.name for s in COMMENT_PARITY_CORPUS}
    assert "postgres_nested_block_before_update" in names
    assert "postgres_nested_block_update_returning" in names
    assert "mysql_hash_comment_before_update" in names
