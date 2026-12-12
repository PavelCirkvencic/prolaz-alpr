"""Integracijski test trajnosti podataka, WAL načina i SQLite backup API-ja (DB-013, DB-015)."""

from __future__ import annotations

from pathlib import Path

from prolaz.domain.clock import FakeClock
from prolaz.persistence.database import Database


def test_wal_persistence_restart_and_consistent_backup(tmp_path: Path) -> None:
    db_path = tmp_path / "podaci s razmakom" / "prolaz.sqlite3"
    backup_path = tmp_path / "backupovi" / "prolaz_backup.sqlite3"

    db = Database(db_path, clock=FakeClock())
    db.apply_migrations()
    mode = db.connection.execute("PRAGMA journal_mode;").fetchone()[0]
    assert str(mode).lower() == "wal"

    with db.transaction() as conn:
        conn.execute(
            """
            INSERT INTO plate_permissions(namespace, plate_key, display_text, created_at_ms, updated_at_ms)
            VALUES ('HR_DEMO', 'ZG1234AB', 'ZG 1234-AB', 1000, 1000);
            """
        )
        conn.execute(
            """
            INSERT INTO visits(id, namespace, plate_key, entry_at_ms, status)
            VALUES ('visit-open-1', 'HR_DEMO', 'ZG1234AB', 1500, 'OPEN');
            """
        )

    # Napravi backup dok je izvorna baza još aktivno otvorena pod WAL-om
    created_backup = db.backup_to(backup_path)
    assert created_backup.exists()

    # Zatvori i ponovno otvori izvornu bazu — otvoren boravak mora preživjeti restart
    db.close()
    reopened = Database(db_path, clock=FakeClock())
    v_row = reopened.connection.execute(
        "SELECT id, status, plate_key FROM visits WHERE id='visit-open-1';"
    ).fetchone()
    assert v_row is not None and v_row["status"] == "OPEN" and v_row["plate_key"] == "ZG1234AB"
    reopened.close()

    # Otvori SAMO backup datoteku (bez ikakvih WAL datoteka izvorne baze) i provjeri sadržaj + FK integritet
    bak_db = Database(backup_path, clock=FakeClock())
    ok, issues = bak_db.verify_integrity()
    assert ok and issues == []
    perm_row = bak_db.connection.execute(
        "SELECT plate_key FROM plate_permissions WHERE namespace='HR_DEMO';"
    ).fetchone()
    bak_visit = bak_db.connection.execute(
        "SELECT status FROM visits WHERE id='visit-open-1';"
    ).fetchone()
    assert perm_row is not None and perm_row["plate_key"] == "ZG1234AB"
    assert bak_visit is not None and bak_visit["status"] == "OPEN"
    bak_db.close()
