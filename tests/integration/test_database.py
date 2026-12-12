"""Integracijski testovi SQLite sheme, migracija, transakcija, FK i UNIQUE ograničenja (DB-001..014)."""

from __future__ import annotations

import sqlite3
import threading
from pathlib import Path

import pytest

from prolaz.domain.clock import FakeClock
from prolaz.persistence.database import Database, DatabaseThreadError
from prolaz.persistence.migrations import applied_migration_versions


def _seed_run(conn: sqlite3.Connection, run_id: str = "run-1") -> None:
    conn.execute(
        """
        INSERT INTO run_metadata(run_id, started_at_ms, app_version, model_manifest_hash, config_hash, source_type)
        VALUES (?, ?, ?, ?, ?, ?);
        """,
        (run_id, 1_796_115_600_000, "0.1.0", None, "cfg-hash-1", "test"),
    )


def test_migrations_idempotent_and_rollback_on_failure(tmp_path: Path) -> None:
    db = Database(tmp_path / "m.sqlite3", clock=FakeClock())
    applied1 = db.apply_migrations()
    assert applied1 == [1]
    assert applied_migration_versions(db) == {1}

    # Ponovno pokretanje ne izvršava migraciju 1 ponovno
    applied2 = db.apply_migrations()
    assert applied2 == []

    # Neuspjela migracija u zasebnom diru mora napraviti rollback i ne povećati verziju
    bad_dir = tmp_path / "bad_mig"
    bad_dir.mkdir()
    (bad_dir / "002_broken.sql").write_text(
        "CREATE TABLE temp_should_rollback(id INTEGER PRIMARY KEY);\n"
        "INVALID SQL SYNTAX HERE;\n",
        encoding="utf-8",
    )
    with pytest.raises(sqlite3.OperationalError):
        db.apply_migrations(migrations_dir=bad_dir)

    assert applied_migration_versions(db) == {1}
    row = db.connection.execute(
        "SELECT name FROM sqlite_master WHERE type='table' AND name='temp_should_rollback';"
    ).fetchone()
    assert row is None
    db.close()


def test_thread_ownership_and_nested_transaction_rollback(tmp_path: Path) -> None:
    db = Database(tmp_path / "tx.sqlite3", clock=FakeClock())
    db.apply_migrations()

    # Druga dretva ne smije koristiti istu konekciju
    err_holder: list[Exception] = []

    def _other_thread() -> None:
        try:
            _ = db.connection
        except Exception as exc:
            err_holder.append(exc)

    t = threading.Thread(target=_other_thread)
    t.start()
    t.join()
    assert len(err_holder) == 1 and isinstance(err_holder[0], DatabaseThreadError)

    # Iznimka nakon prvog upisa vraća oba upisa (i ugniježđeni blok ne radi skriveni commit)
    with pytest.raises(RuntimeError, match="boom"):
        with db.transaction() as conn:
            _seed_run(conn, "run-tx-1")
            with db.transaction() as inner:
                inner.execute(
                    "INSERT INTO audit_log(action, entity_type, entity_id, created_at_ms) VALUES ('A','T','1',100);"
                )
            raise RuntimeError("boom")

    assert db.connection.execute("SELECT COUNT(*) FROM run_metadata;").fetchone()[0] == 0
    assert db.connection.execute("SELECT COUNT(*) FROM audit_log;").fetchone()[0] == 0
    db.close()


def test_schema_constraints_enforced_by_sqlite(tmp_path: Path) -> None:
    db = Database(tmp_path / "constraints.sqlite3", clock=FakeClock())
    db.apply_migrations()
    conn = db.connection

    # 1. plate_permissions: UNIQUE(namespace, plate_key) i valid_until > valid_from
    with db.transaction():
        conn.execute(
            """
            INSERT INTO plate_permissions(namespace, plate_key, display_text, valid_from_ms, valid_until_ms, created_at_ms, updated_at_ms)
            VALUES ('HR_DEMO', 'ZG1234AB', 'ZG 1234-AB', 1000, 2000, 1000, 1000);
            """
        )

    with pytest.raises(sqlite3.IntegrityError):
        with db.transaction():
            conn.execute(
                """
                INSERT INTO plate_permissions(namespace, plate_key, display_text, created_at_ms, updated_at_ms)
                VALUES ('HR_DEMO', 'ZG1234AB', 'ZG 1234-AB', 1000, 1000);
                """
            )

    with pytest.raises(sqlite3.IntegrityError):
        with db.transaction():
            conn.execute(
                """
                INSERT INTO plate_permissions(namespace, plate_key, display_text, valid_from_ms, valid_until_ms, created_at_ms, updated_at_ms)
                VALUES ('HR_DEMO', 'ST111AA', 'ST 111-AA', 2000, 2000, 1000, 1000);
                """
            )

    # 2. observations: dopušta ocr_score=NULL bez zamjene s 0
    with db.transaction():
        conn.execute(
            """
            INSERT INTO observations(id, source_id, source_epoch, frame_id, captured_monotonic_ns, captured_at_ms,
                raw_text, plate_key, profile, bbox_x1, bbox_y1, bbox_x2, bbox_y2, detection_score, ocr_score, valid_format)
            VALUES ('obs-1', 'cam:0', 'ep-1', 1, 100, 1000, 'ZG1234AB', 'ZG1234AB', 'HR_DEMO', 10, 10, 100, 50, 0.9, NULL, 1);
            """
        )
    obs_row = conn.execute("SELECT ocr_score FROM observations WHERE id='obs-1';").fetchone()
    assert obs_row["ocr_score"] is None

    # 3. access_events: UNIQUE(episode_key) i FK na run_metadata
    with db.transaction():
        _seed_run(conn, "run-1")
        conn.execute(
            """
            INSERT INTO access_events(id, episode_key, observation_id, permission_id, permission_revision,
                plate_key, namespace, direction, decision, reason, occurred_at_ms, run_id)
            VALUES ('ev-1', 'ep-1:t1:ENTRY', 'obs-1', 1, 1, 'ZG1234AB', 'HR_DEMO', 'ENTRY', 'ALLOWED', 'OK', 1000, 'run-1');
            """
        )
    with pytest.raises(sqlite3.IntegrityError):
        with db.transaction():
            conn.execute(
                """
                INSERT INTO access_events(id, episode_key, plate_key, namespace, direction, decision, reason, occurred_at_ms, run_id)
                VALUES ('ev-2', 'ep-1:t1:ENTRY', 'ZG1234AB', 'HR_DEMO', 'ENTRY', 'ALLOWED', 'DUP', 1001, 'run-1');
                """
            )

    # 4. barrier_commands: UNIQUE(access_event_id) i FK onemogućuje siroče
    with db.transaction():
        conn.execute(
            "INSERT INTO barrier_commands(id, access_event_id, state, created_at_ms) VALUES ('cmd-1', 'ev-1', 'PENDING', 1000);"
        )
    with pytest.raises(sqlite3.IntegrityError):
        with db.transaction():
            conn.execute(
                "INSERT INTO barrier_commands(id, access_event_id, state, created_at_ms) VALUES ('cmd-2', 'ev-1', 'PENDING', 1001);"
            )
    with pytest.raises(sqlite3.IntegrityError):
        with db.transaction():
            conn.execute(
                "INSERT INTO barrier_commands(id, access_event_id, state, created_at_ms) VALUES ('cmd-orphan', 'ev-missing', 'PENDING', 1001);"
            )

    # 5. passages: UNIQUE(barrier_command_id)
    with db.transaction():
        conn.execute(
            "INSERT INTO passages(id, barrier_command_id, direction, confirmed_at_ms, origin) VALUES ('pas-1', 'cmd-1', 'ENTRY', 1500, 'SIMULATED');"
        )
    with pytest.raises(sqlite3.IntegrityError):
        with db.transaction():
            conn.execute(
                "INSERT INTO passages(id, barrier_command_id, direction, confirmed_at_ms, origin) VALUES ('pas-2', 'cmd-1', 'ENTRY', 1600, 'SIMULATED');"
            )

    # 6. visits: partial UNIQUE za jedan otvoren boravak po (namespace, plate_key); različit namespace dopušten
    with db.transaction():
        conn.execute(
            "INSERT INTO visits(id, namespace, plate_key, entry_passage_id, entry_at_ms, status) VALUES ('v-1', 'HR_DEMO', 'ZG1234AB', 'pas-1', 1500, 'OPEN');"
        )
        conn.execute(
            "INSERT INTO visits(id, namespace, plate_key, entry_at_ms, status) VALUES ('v-other-ns', 'LATIN_GENERAL', 'ZG1234AB', 1500, 'OPEN');"
        )
    with pytest.raises(sqlite3.IntegrityError):
        with db.transaction():
            conn.execute(
                "INSERT INTO visits(id, namespace, plate_key, entry_at_ms, status) VALUES ('v-dup', 'HR_DEMO', 'ZG1234AB', 1600, 'OPEN');"
            )

    # Negativno trajanje za CLOSED odbijeno, ali CLOCK_ANOMALY dopušten
    with pytest.raises(sqlite3.IntegrityError):
        with db.transaction():
            conn.execute(
                "INSERT INTO visits(id, namespace, plate_key, entry_at_ms, exit_at_ms, duration_s, status) VALUES ('v-neg', 'HR_DEMO', 'RI731MN', 2000, 1000, -1.0, 'CLOSED');"
            )
    with db.transaction():
        conn.execute(
            "INSERT INTO visits(id, namespace, plate_key, entry_at_ms, exit_at_ms, duration_s, status) VALUES ('v-anom', 'HR_DEMO', 'RI731MN', 2000, 1000, NULL, 'CLOCK_ANOMALY');"
        )

    ok, issues = db.verify_integrity()
    assert ok and issues == []
    db.close()
