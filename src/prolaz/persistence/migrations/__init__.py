"""Verzionirani transakcijski pokretač SQL migracija (DB-002)."""

from __future__ import annotations

import re
import sqlite3
from pathlib import Path

from prolaz.domain.clock import Clock, SystemClock
from prolaz.persistence.database import Database

MIGRATION_FILE_RE = re.compile(r"^(\d+)_([a-zA-Z0-9_\-]+)\.sql$")


def _default_migrations_dir() -> Path:
    return Path(__file__).resolve().parent


def _ensure_migrations_table(conn: sqlite3.Connection) -> None:
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS schema_migrations (
            version INTEGER PRIMARY KEY,
            name TEXT NOT NULL,
            applied_at_ms INTEGER NOT NULL
        );
        """
    )


def discover_migrations(migrations_dir: Path | None = None) -> list[tuple[int, str, Path]]:
    """Pronalazi i sortira numerirane .sql migracijske datoteke."""
    folder = migrations_dir or _default_migrations_dir()
    found: list[tuple[int, str, Path]] = []
    seen_versions: set[int] = set()
    for path in sorted(folder.glob("*.sql"), key=lambda p: p.name):
        m = MIGRATION_FILE_RE.match(path.name)
        if not m:
            continue
        ver = int(m.group(1))
        name = m.group(2)
        if ver in seen_versions:
            raise ValueError(f"Duplicirana verzija migracije: {ver} ({path.name}).")
        seen_versions.add(ver)
        found.append((ver, name, path))
    found.sort(key=lambda item: item[0])
    return found


def _split_sql_statements(sql_text: str) -> list[str]:
    """Sigurno razdvaja SQL skriptu na pojedinačne izjave koristeći sqlite3.complete_statement."""
    statements: list[str] = []
    buf: list[str] = []
    for line in sql_text.splitlines():
        stripped = line.strip()
        if not buf and (not stripped or stripped.startswith("--")):
            continue
        buf.append(line)
        candidate = "\n".join(buf).strip()
        if candidate and sqlite3.complete_statement(candidate):
            statements.append(candidate)
            buf = []
    leftover = "\n".join(buf).strip()
    if leftover and not all(ln.strip().startswith("--") or not ln.strip() for ln in buf):
        statements.append(leftover)
    return statements


def applied_migration_versions(db: Database) -> set[int]:
    conn = db.connection
    _ensure_migrations_table(conn)
    rows = conn.execute("SELECT version FROM schema_migrations ORDER BY version;").fetchall()
    return {int(r["version"]) for r in rows}


def apply_all_migrations(
    db: Database,
    *,
    migrations_dir: Path | None = None,
    clock: Clock | None = None,
) -> list[int]:
    """Serijski i transakcijski primjenjuje sve neprimijenjene migracije (rollback pri grešci)."""
    active_clock = clock or SystemClock()
    _ensure_migrations_table(db.connection)
    already_applied = applied_migration_versions(db)
    newly_applied: list[int] = []

    for version, name, sql_path in discover_migrations(migrations_dir):
        if version in already_applied:
            continue
        sql_text = sql_path.read_text(encoding="utf-8")
        statements = _split_sql_statements(sql_text)
        with db.transaction() as conn:
            for stmt in statements:
                conn.execute(stmt)
            conn.execute(
                "INSERT INTO schema_migrations(version, name, applied_at_ms) VALUES (?, ?, ?);",
                (version, name, active_clock.utc_ms()),
            )
        newly_applied.append(version)

    return newly_applied
