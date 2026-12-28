"""Fast SQL operation / collection extraction with LRU caching."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import TYPE_CHECKING

from atla.sql_scan import dialect_name, iter_sql_spans, scan_rules, strip_comments

if TYPE_CHECKING:
    from atla.dialect import Dialect

_LEADING_WS = re.compile(r"^\s+")
_IDENT = re.compile(r'(?:"([^"]+)"|`([^`]+)`|\[([^\]]+)\]|([A-Za-z_][\w$]*))')
_FROM = re.compile(
    r"\bFROM\s+(?P<table>(?:\"[^\"]+\"|`[^`]+`|\[[^\]]+\]|[A-Za-z_][\w$]*)"
    r"(?:\s*\.\s*(?:\"[^\"]+\"|`[^`]+`|\[[^\]]+\]|[A-Za-z_][\w$]*))?)",
    re.IGNORECASE,
)
_INTO = re.compile(
    r"\bINTO\s+(?P<table>(?:\"[^\"]+\"|`[^`]+`|\[[^\]]+\]|[A-Za-z_][\w$]*)"
    r"(?:\s*\.\s*(?:\"[^\"]+\"|`[^`]+`|\[[^\]]+\]|[A-Za-z_][\w$]*))?)",
    re.IGNORECASE,
)
_UPDATE = re.compile(
    r"\bUPDATE\s+(?P<table>(?:\"[^\"]+\"|`[^`]+`|\[[^\]]+\]|[A-Za-z_][\w$]*)"
    r"(?:\s*\.\s*(?:\"[^\"]+\"|`[^`]+`|\[[^\]]+\]|[A-Za-z_][\w$]*))?)",
    re.IGNORECASE,
)
_COPY = re.compile(
    r"\bCOPY\s+(?P<table>(?:\"[^\"]+\"|`[^`]+`|\[[^\]]+\]|[A-Za-z_][\w$]*)"
    r"(?:\s*\.\s*(?:\"[^\"]+\"|`[^`]+`|\[[^\]]+\]|[A-Za-z_][\w$]*))?)",
    re.IGNORECASE,
)


def _mask_parens(sql: str, dialect: str | None) -> str:
    """Replace content within balanced parentheses with spaces to avoid false-positive clauses."""
    out: list[str] = []
    depth = 0
    for kind, text in iter_sql_spans(sql, scan_rules(dialect)):
        if kind != "code":
            out.append(" " * len(text) if depth > 0 else text)
            continue
        for ch in text:
            if ch == "(":
                depth += 1
                out.append("(")
            elif ch == ")":
                if depth > 0:
                    depth -= 1
                out.append(")")
            else:
                out.append(" " if depth > 0 else ch)
    return "".join(out)


def _strip_ident(raw: str) -> str:
    raw = raw.strip()
    if "." in raw:
        raw = raw.rsplit(".", 1)[-1].strip()
    match = _IDENT.fullmatch(raw)
    if match is None:
        return raw.strip("\"'`[]")
    return next(g for g in match.groups() if g is not None)


def _extract_with_mode(sql: str, dialect: str | None) -> tuple[str, str | None]:
    cleaned = strip_comments(sql, dialect)
    cleaned = _LEADING_WS.sub("", cleaned)
    upper = cleaned[:16].upper()
    if upper.startswith("WITH"):
        # CTEs embed their own FROM clauses; avoid attributing the wrong table.
        return "SELECT", None
    if upper.startswith("SELECT"):
        masked = _mask_parens(cleaned, dialect)
        match = _FROM.search(masked)
        return "SELECT", _strip_ident(match.group("table")) if match else None
    if upper.startswith("INSERT"):
        masked = _mask_parens(cleaned, dialect)
        match = _INTO.search(masked)
        return "INSERT", _strip_ident(match.group("table")) if match else None
    if upper.startswith("UPDATE"):
        masked = _mask_parens(cleaned, dialect)
        match = _UPDATE.search(masked)
        return "UPDATE", _strip_ident(match.group("table")) if match else None
    if upper.startswith("DELETE"):
        masked = _mask_parens(cleaned, dialect)
        match = _FROM.search(masked)
        return "DELETE", _strip_ident(match.group("table")) if match else None
    if upper.startswith("COPY"):
        match = _COPY.search(cleaned)
        return "COPY", _strip_ident(match.group("table")) if match else None
    if upper.startswith("BEGIN"):
        return "BEGIN", None
    if upper.startswith("COMMIT"):
        return "COMMIT", None
    if upper.startswith("ROLLBACK"):
        return "ROLLBACK", None
    if upper.startswith("SAVEPOINT") or upper.startswith("RELEASE"):
        return "SAVEPOINT", None
    token = cleaned.split(None, 1)[0].upper() if cleaned else "UNKNOWN"
    return token, None


@lru_cache(maxsize=2048)
def _extract_sql_meta_cached(sql: str, dialect: str | None) -> tuple[str, str | None]:
    if dialect is not None:
        return _extract_with_mode(sql, dialect)

    # Dialect not explicitly provided:
    # If query contains MySQL backtick identifier quotes, prefer MySQL mode.
    if "`" in sql:
        return _extract_with_mode(sql, "mysql")
    # Try the generic (PostgreSQL / SQLite) rules first
    op, coll = _extract_with_mode(sql, None)
    if coll is not None:
        return op, coll
    # Try MySQL escaping rules (``#`` comments, ``--`` whitespace, backslash)
    op_mysql, coll_mysql = _extract_with_mode(sql, "mysql")
    if coll_mysql is not None:
        return op_mysql, coll_mysql
    return op, coll


def extract_sql_meta(
    sql: str,
    dialect: Dialect | str | None = None,
) -> tuple[str, str | None]:
    """Return ``(operation_name, collection_name)`` for a SQL statement."""
    return _extract_sql_meta_cached(sql, dialect_name(dialect))
