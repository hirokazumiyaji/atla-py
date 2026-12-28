"""Shared dialect-aware SQL scanner for comments and literals.

The compiler (placeholder binding), the replica router (write detection), and
``sql_meta`` (operation extraction) all read SQL through this module, so they
agree on where comments and quoted text begin and end.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Literal

if TYPE_CHECKING:
    from atla.dialect import Dialect

SpanKind = Literal["code", "comment", "literal"]


@dataclass(frozen=True, slots=True)
class ScanRules:
    """Lexical rules for one SQL dialect family."""

    nested_block_comments: bool = False
    mysql_line_comments: bool = False  # ``#`` comments and ``-- `` whitespace rule
    backslash_escapes: bool = False
    escape_strings: bool = False  # Postgres ``E'...'``
    dollar_quotes: bool = False
    backtick_quotes: bool = False
    bracket_quotes: bool = False
    cr_ends_line_comment: bool = False


_POSTGRES = ScanRules(
    nested_block_comments=True,
    escape_strings=True,
    dollar_quotes=True,
    cr_ends_line_comment=True,
)
_MYSQL = ScanRules(mysql_line_comments=True, backslash_escapes=True, backtick_quotes=True)
_SQLITE = ScanRules(backtick_quotes=True, bracket_quotes=True)
# Used when the dialect is unknown: accepts the common non-MySQL quoting styles.
_GENERIC = ScanRules(
    nested_block_comments=True,
    escape_strings=True,
    dollar_quotes=True,
    backtick_quotes=True,
    bracket_quotes=True,
    cr_ends_line_comment=True,
)

_RULES: dict[str, ScanRules] = {
    "postgres": _POSTGRES,
    "postgresql": _POSTGRES,
    "cockroach": _POSTGRES,
    "cockroachdb": _POSTGRES,
    "mysql": _MYSQL,
    "tidb": _MYSQL,
    "mariadb": _MYSQL,
    "sqlite": _SQLITE,
}


def dialect_name(dialect: Dialect | str | None) -> str | None:
    """Return the lower-cased dialect name, or None when unavailable."""
    if dialect is None:
        return None
    name = dialect if isinstance(dialect, str) else getattr(dialect, "name", None)
    return name.lower() if isinstance(name, str) else None


def scan_rules(dialect: Dialect | str | None) -> ScanRules:
    """Return the lexical rules for *dialect*."""
    name = dialect_name(dialect)
    return _GENERIC if name is None else _RULES.get(name, _GENERIC)


def _is_ident_char(ch: str) -> bool:
    return ch.isalnum() or ch in ("_", "$")


def _line_comment_end(sql: str, start: int, rules: ScanRules) -> int:
    n = len(sql)
    end = sql.find("\n", start)
    end = n if end < 0 else end
    if rules.cr_ends_line_comment:
        cr = sql.find("\r", start, end)
        if cr >= 0:
            end = cr
    return end if end == n else end + 1


def _block_comment_end(sql: str, start: int, nested: bool) -> int:
    n = len(sql)
    if not nested:
        end = sql.find("*/", start + 2)
        return n if end < 0 else end + 2
    depth = 1
    j = start + 2
    while j < n and depth:
        if sql.startswith("/*", j):
            depth += 1
            j += 2
        elif sql.startswith("*/", j):
            depth -= 1
            j += 2
        else:
            j += 1
    return j


def _quoted_end(sql: str, start: int, quote: str, backslash: bool) -> int:
    n = len(sql)
    j = start + 1
    while j < n:
        ch = sql[j]
        if backslash and ch == "\\":
            j += 2
            continue
        if ch == quote:
            if j + 1 < n and sql[j + 1] == quote:
                j += 2
                continue
            return j + 1
        j += 1
    return n


def _dollar_quote_end(sql: str, start: int) -> int:
    n = len(sql)
    if start > 0 and _is_ident_char(sql[start - 1]):
        return -1
    j = start + 1
    if j < n and sql[j] != "$":
        if not (sql[j].isalpha() or sql[j] == "_"):
            return -1
        while j < n and (sql[j].isalnum() or sql[j] == "_"):
            j += 1
    if j >= n or sql[j] != "$":
        return -1
    tag = sql[start : j + 1]
    close = sql.find(tag, j + 1)
    return -1 if close < 0 else close + len(tag)


def _bracket_end(sql: str, start: int) -> int:
    n = len(sql)
    j = start + 1
    while j < n:
        ch = sql[j]
        if ch in ("'", '"', "`", "["):
            # Quotes or nested brackets mean an array or expression.
            return -1
        if ch == "]":
            return j + 1
        j += 1
    return -1


def iter_sql_spans(sql: str, rules: ScanRules) -> list[tuple[SpanKind, str]]:
    """Split *sql* into ``(kind, text)`` spans that concatenate back to *sql*."""
    spans: list[tuple[SpanKind, str]] = []
    n = len(sql)
    i = 0
    code_start = 0

    def emit(kind: SpanKind, start: int, end: int) -> int:
        nonlocal code_start
        if start > code_start:
            spans.append(("code", sql[code_start:start]))
        spans.append((kind, sql[start:end]))
        code_start = end
        return end

    while i < n:
        ch = sql[i]
        if ch == "-" and sql.startswith("--", i):
            if rules.mysql_line_comments and i + 2 < n:
                nxt = sql[i + 2]
                if not (nxt.isspace() or ord(nxt) < 0x20 or ord(nxt) == 0x7F):
                    i += 1
                    continue
            i = emit("comment", i, _line_comment_end(sql, i, rules))
        elif ch == "#" and rules.mysql_line_comments:
            i = emit("comment", i, _line_comment_end(sql, i, rules))
        elif ch == "/" and sql.startswith("/*", i):
            i = emit("comment", i, _block_comment_end(sql, i, rules.nested_block_comments))
        elif ch == "'":
            escape = rules.backslash_escapes or (
                rules.escape_strings
                and i > 0
                and sql[i - 1] in ("E", "e")
                and (i == 1 or not _is_ident_char(sql[i - 2]))
            )
            i = emit("literal", i, _quoted_end(sql, i, "'", escape))
        elif ch == '"':
            i = emit("literal", i, _quoted_end(sql, i, '"', rules.backslash_escapes))
        elif ch == "`" and rules.backtick_quotes:
            i = emit("literal", i, _quoted_end(sql, i, "`", False))
        elif ch == "$" and rules.dollar_quotes and (end := _dollar_quote_end(sql, i)) >= 0:
            i = emit("literal", i, end)
        elif ch == "[" and rules.bracket_quotes and (end := _bracket_end(sql, i)) >= 0:
            i = emit("literal", i, end)
        else:
            i += 1

    if code_start < n:
        spans.append(("code", sql[code_start:]))
    return spans


def strip_comments(sql: str, dialect: Dialect | str | None = None) -> str:
    """Replace each SQL comment with a space, keeping code and literals intact."""
    rules = scan_rules(dialect)
    if "--" not in sql and "/*" not in sql and not (rules.mysql_line_comments and "#" in sql):
        return sql
    return "".join(" " if kind == "comment" else text for kind, text in iter_sql_spans(sql, rules))
