"""Upravljanje SQLite konekcijom s jednim zapisivačem, transakcijama i dosljednim backupom (DB-001, 012, 013)."""

from __future__ import annotations

import sqlite3
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from prolaz.domain.clock import Clock, SystemClock


class DatabaseThreadError(RuntimeError):
    """Pokušaj nesigurnog korištenja iste SQLite konekcije iz druge dretve."""


class Database:
    """SQLite omotač s WAL načinom, stranim ključevima, jednim vlasnikom dretve i ugniježđenim transakcijama."""

    def __init__(
        self,
        db_path: Path | str,
        *,
        busy_timeout_ms: int = 5000,
        clock: Clock | None = None,
    ) -> None:
        self._path = Path(db_path).expanduser().resolve()
        self._path.parent.mkdir(parents=True, exist_ok=True)
        self._busy_timeout_ms = int(busy_timeout_ms)
        self._clock = clock or SystemClock()

        self._owner_thread_id: int = threading.get_ident()
        self._tx_depth: int = 0
        self._conn: sqlite3.Connection | None = self._open_connection()

    @property
    def path(self) -> Path:
        return self._path

    @property
    def is_open(self) -> bool:
        return self._conn is not None

    @property
    def in_transaction(self) -> bool:
        return self._tx_depth > 0

    def _open_connection(self) -> sqlite3.Connection:
        conn = sqlite3.connect(
            str(self._path),
            timeout=self._busy_timeout_ms / 1000.0,
            isolation_level=None,  # Eksplicitno upravljanje transakcijama (BEGIN / COMMIT / ROLLBACK)
            check_same_thread=True,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute(f"PRAGMA busy_timeout = {self._busy_timeout_ms};")
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        return conn

    def _require_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            raise RuntimeError("Baza podataka je zatvorena.")
        current_tid = threading.get_ident()
        if current_tid != self._owner_thread_id:
            raise DatabaseThreadError(
                f"SQLite konekcija pripada dretvi {self._owner_thread_id}, "
                f"a pozvana je iz dretve {current_tid}. Ne dijelite konekciju među dretvama."
            )
        return self._conn

    @property
    def connection(self) -> sqlite3.Connection:
        return self._require_conn()

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Transakcijski kontekst: vanjski koristi BEGIN IMMEDIATE, unutarnji SAVEPOINT.

        Unutarnje servisne metode nikada ne mogu prijevremeno potvrditi vanjsku transakciju.
        Iznimka unutar bloka vraća sve promjene (ROLLBACK / ROLLBACK TO SAVEPOINT).
        """
        conn = self._require_conn()
        if self._tx_depth == 0:
            conn.execute("BEGIN IMMEDIATE;")
            self._tx_depth = 1
            try:
                yield conn
                conn.execute("COMMIT;")
            except BaseException:
                conn.execute("ROLLBACK;")
                raise
            finally:
                self._tx_depth = 0
        else:
            sp_name = f"sp_prolaz_{self._tx_depth}"
            conn.execute(f"SAVEPOINT {sp_name};")
            self._tx_depth += 1
            try:
                yield conn
                conn.execute(f"RELEASE SAVEPOINT {sp_name};")
            except BaseException:
                conn.execute(f"ROLLBACK TO SAVEPOINT {sp_name};")
                conn.execute(f"RELEASE SAVEPOINT {sp_name};")
                raise
            finally:
                self._tx_depth -= 1

    def apply_migrations(self, migrations_dir: Path | None = None) -> list[int]:
        """Primjenjuje sve neprimijenjene SQL migracije transakcijski i vraća njihove verzije."""
        from prolaz.persistence.migrations import apply_all_migrations  # noqa: PLC0415

        return apply_all_migrations(self, migrations_dir=migrations_dir, clock=self._clock)

    def backup_to(self, target_path: Path | str) -> Path:
        """Izrađuje dosljednu sigurnosnu kopiju pomoću SQLite Backup API-ja (sigurno pod WAL-om)."""
        conn = self._require_conn()
        dest = Path(target_path).expanduser().resolve()
        if dest == self._path:
            raise ValueError("Odredište backupa ne smije biti isto kao aktivna baza.")
        dest.parent.mkdir(parents=True, exist_ok=True)
        if dest.exists():
            dest.unlink()

        dest_conn = sqlite3.connect(str(dest))
        try:
            with dest_conn:
                conn.backup(dest_conn)
            dest_conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")
        finally:
            dest_conn.close()
        return dest

    def verify_integrity(self) -> tuple[bool, list[str]]:
        """Provjerava PRAGMA integrity_check i PRAGMA foreign_key_check."""
        conn = self._require_conn()
        issues: list[str] = []
        ic_rows = conn.execute("PRAGMA integrity_check;").fetchall()
        for row in ic_rows:
            if row[0] != "ok":
                issues.append(f"integrity_check: {row[0]}")
        fk_rows = conn.execute("PRAGMA foreign_key_check;").fetchall()
        for row in fk_rows:
            issues.append(f"foreign_key_check: {tuple(row)}")
        return len(issues) == 0, issues

    def close(self) -> None:
        if self._conn is not None:
            conn = self._require_conn()
            try:
                conn.execute("PRAGMA wal_checkpoint(PASSIVE);")
            except sqlite3.Error:
                pass
            finally:
                conn.close()
                self._conn = None
