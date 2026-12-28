"""Shared SQL lexical scanning for comments and literals.

Used by the compiler (placeholder rebinding), read/replica routing (write
detection), and ``sql_meta`` (operation extraction) so comment rules cannot
drift apart again.
"""

from __future__ import annotations

from typing import Literal

from atla.dialect import Dialect

SpanKind = Literal["code", "comment", "literal"]

_MYSQL_FAMILY = frozenset({"mysql", "tidb", "mariadb"})
_NESTED_BLOCK_FAMILY = frozenset({"postgres", "cockroach"})


def dialect_name(dialect: Dialect | str | None) -> str | None:
    if dialect is None:
        return None
    if isinstance(dialect, str):
        return dialect.lower()
    name = getattr(dialect, "name", None)
    return name.lower() if isinstance(name, str) else None


def scan_options(dialect: Dialect | str | None) -> tuple[bool, bool, bool]:
    """Return ``(mysql_backslash, nested_block_comments, hash_line_comments)``.

    MySQL-family dialects also apply the ``--`` whitespace rule via
    ``hash_line_comments`` (same flag gates both ``#`` and MySQL ``--``).
    """
    name = dialect_name(dialect)
    if name is None:
        return False, False, False
    mysqlish = name in _MYSQL_FAMILY
    nested = name in _NESTED_BLOCK_FAMILY
    return mysqlish, nested, mysqlish


def iter_sql_spans(
    sql: str,
    *,
    mysql_backslash: bool = False,
    nested_block_comments: bool = False,
    hash_line_comments: bool = False,
) -> list[tuple[SpanKind, str]]:
    """Split SQL into ``(kind, text)`` spans for code, comments, and literals."""
    spans: list[tuple[SpanKind, str]] = []
    i = 0
    n = len(sql)
    code_start = 0

    def flush_code(end: int) -> None:
        nonlocal code_start
        if end > code_start:
            spans.append(("code", sql[code_start:end]))
        code_start = end

    while i < n:
        ch = sql[i]
        # MySQL ``#`` line comment
        if hash_line_comments and ch == "#":
            flush_code(i)
            end = sql.find("\n", i)
            if end < 0:
                spans.append(("comment", sql[i:]))
                return spans
            spans.append(("comment", sql[i : end + 1]))
            i = end + 1
            code_start = i
            continue
        # Line comment ``--`` (MySQL requires whitespace / EOL after ``--``)
        if ch == "-" and i + 1 < n and sql[i + 1] == "-":
            if hash_line_comments and i + 2 < n and sql[i + 2] not in (" ", "\t", "\r", "\n"):
                i += 1
                continue
            flush_code(i)
            end = sql.find("\n", i)
            if end < 0:
                spans.append(("comment", sql[i:]))
                return spans
            spans.append(("comment", sql[i : end + 1]))
            i = end + 1
            code_start = i
            continue
        # Block comment (Postgres / Cockroach allow nesting)
        if ch == "/" and i + 1 < n and sql[i + 1] == "*":
            flush_code(i)
            if nested_block_comments:
                depth = 1
                j = i + 2
                while j < n and depth:
                    if sql[j] == "/" and j + 1 < n and sql[j + 1] == "*":
                        depth += 1
                        j += 2
                        continue
                    if sql[j] == "*" and j + 1 < n and sql[j + 1] == "/":
                        depth -= 1
                        j += 2
                        continue
                    j += 1
                spans.append(("comment", sql[i:j]))
                i = j
                code_start = i
                continue
            end = sql.find("*/", i + 2)
            end = n if end < 0 else end + 2
            spans.append(("comment", sql[i:end]))
            i = end
            code_start = i
            continue
        # Dollar-quoted string (Postgres)
        if ch == "$":
            if i == 0 or (not sql[i - 1].isalnum() and sql[i - 1] not in ("_", "$")):
                tag_end = i + 1
                while tag_end < n and (sql[tag_end].isalnum() or sql[tag_end] == "_"):
                    tag_end += 1
                if tag_end < n and sql[tag_end] == "$":
                    tag = sql[i : tag_end + 1]
                    close = sql.find(tag, tag_end + 1)
                    if close >= 0:
                        flush_code(i)
                        end = close + len(tag)
                        spans.append(("literal", sql[i:end]))
                        i = end
                        code_start = i
                        continue
        # Single-quoted literal (incl. Postgres ``E'...'`` escape strings)
        if ch == "'":
            flush_code(i)
            is_pg_escape = (
                i > 0
                and sql[i - 1] in ("E", "e")
                and (i == 1 or not (sql[i - 2].isalnum() or sql[i - 2] in ("_", "$")))
            )
            use_backslash = mysql_backslash or is_pg_escape
            j = i + 1
            while j < n:
                if use_backslash and sql[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if sql[j] == "'":
                    if j + 1 < n and sql[j + 1] == "'":
                        j += 2
                        continue
                    j += 1
                    break
                j += 1
            spans.append(("literal", sql[i:j]))
            i = j
            code_start = i
            continue
        # Double-quoted identifier/literal
        if ch == '"':
            flush_code(i)
            j = i + 1
            while j < n:
                if mysql_backslash and sql[j] == "\\" and j + 1 < n:
                    j += 2
                    continue
                if sql[j] == '"':
                    if j + 1 < n and sql[j + 1] == '"':
                        j += 2
                        continue
                    j += 1
                    break
                j += 1
            spans.append(("literal", sql[i:j]))
            i = j
            code_start = i
            continue
        # MySQL backtick identifier
        if ch == "`":
            flush_code(i)
            j = i + 1
            while j < n:
                if sql[j] == "`":
                    if j + 1 < n and sql[j + 1] == "`":
                        j += 2
                        continue
                    j += 1
                    break
                j += 1
            spans.append(("literal", sql[i:j]))
            i = j
            code_start = i
            continue
        # SQLite / T-SQL bracket-quoted identifier
        if ch == "[":
            j = i + 1
            is_ident = False
            while j < n:
                c = sql[j]
                if c in ("'", '"', "`", "["):
                    # Nested quotes/brackets → array/expression, not an ident.
                    break
                if c == "]":
                    if j + 1 < n and sql[j + 1] == "]":
                        j += 2
                        continue
                    is_ident = True
                    break
                j += 1
            if is_ident:
                flush_code(i)
                spans.append(("literal", sql[i : j + 1]))
                i = j + 1
                code_start = i
                continue
            i += 1
            continue
        i += 1

    flush_code(n)
    return spans


def iter_raw_code_spans(
    sql: str,
    *,
    mysql_backslash: bool = False,
    nested_block_comments: bool = False,
    hash_line_comments: bool = False,
) -> list[tuple[bool, str]]:
    """Compatibility wrapper: ``(is_code, text)`` spans for the compiler."""
    return [
        (kind == "code", text)
        for kind, text in iter_sql_spans(
            sql,
            mysql_backslash=mysql_backslash,
            nested_block_comments=nested_block_comments,
            hash_line_comments=hash_line_comments,
        )
    ]


def strip_leading_sql_comments(sql: str, dialect: Dialect | str | None = None) -> str:
    """Remove leading whitespace and comments before verb matching."""
    mysql_backslash, nested, hash_comments = scan_options(dialect)
    spans = iter_sql_spans(
        sql,
        mysql_backslash=mysql_backslash,
        nested_block_comments=nested,
        hash_line_comments=hash_comments,
    )
    out: list[str] = []
    started = False
    for kind, text in spans:
        if not started:
            if kind == "comment":
                continue
            if kind == "literal":
                started = True
                out.append(text)
                continue
            stripped = text.lstrip()
            if not stripped:
                continue
            started = True
            out.append(stripped)
            continue
        out.append(text)
    return "".join(out)


def strip_comments(sql: str, dialect: Dialect | str | None = None) -> str:
    """Strip comments while preserving string/identifier literals (as spaces)."""
    mysql_backslash, nested, hash_comments = scan_options(dialect)
    # When dialect is unknown, prefer non-nested / non-hash; callers that need
    # MySQL heuristics pass an explicit dialect or name.
    parts: list[str] = []
    for kind, text in iter_sql_spans(
        sql,
        mysql_backslash=mysql_backslash,
        nested_block_comments=nested,
        hash_line_comments=hash_comments,
    ):
        if kind == "comment":
            parts.append(" ")
        else:
            parts.append(text)
    return "".join(parts)


def first_code_keyword(sql: str, dialect: Dialect | str | None = None) -> str | None:
    """Return the first significant SQL keyword outside comments/literals."""
    mysql_backslash, nested, hash_comments = scan_options(dialect)
    for kind, text in iter_sql_spans(
        sql,
        mysql_backslash=mysql_backslash,
        nested_block_comments=nested,
        hash_line_comments=hash_comments,
    ):
        if kind != "code":
            continue
        for token in text.split():
            return token.upper().rstrip(";(,")
    return None
