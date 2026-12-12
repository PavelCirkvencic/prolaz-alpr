"""SQLite repozitoriji (čisti podatkovni sloj bez poslovnog odobravanja i bez skrivenih commitova)."""

from __future__ import annotations

import json
import sqlite3
from dataclasses import asdict, dataclass
from typing import Any

from prolaz.persistence.database import Database

MAX_PAGE_LIMIT = 500


@dataclass(frozen=True)
class PlatePermissionRecord:
    """Tipizirani redak tablice plate_permissions."""

    id: int
    namespace: str
    plate_key: str
    display_text: str
    owner_label: str
    notes: str
    enabled: bool
    valid_from_ms: int | None
    valid_until_ms: int | None
    entry_allowed: bool
    exit_allowed: bool
    revision: int
    created_at_ms: int
    updated_at_ms: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _row_to_permission(row: sqlite3.Row) -> PlatePermissionRecord:
    return PlatePermissionRecord(
        id=int(row["id"]),
        namespace=str(row["namespace"]),
        plate_key=str(row["plate_key"]),
        display_text=str(row["display_text"]),
        owner_label=str(row["owner_label"]),
        notes=str(row["notes"]),
        enabled=bool(row["enabled"]),
        valid_from_ms=int(row["valid_from_ms"]) if row["valid_from_ms"] is not None else None,
        valid_until_ms=int(row["valid_until_ms"]) if row["valid_until_ms"] is not None else None,
        entry_allowed=bool(row["entry_allowed"]),
        exit_allowed=bool(row["exit_allowed"]),
        revision=int(row["revision"]),
        created_at_ms=int(row["created_at_ms"]),
        updated_at_ms=int(row["updated_at_ms"]),
    )


class PermissionRepository:
    """Repozitorij nad tablicama plate_permissions i audit_log (PERM-001, PERM-005)."""

    def __init__(self, db: Database) -> None:
        self._db = db

    def get_permission(self, namespace: str, plate_key: str) -> PlatePermissionRecord | None:
        """Dohvaća pravo isključivo po paru (namespace, plate_key)."""
        if not namespace or not plate_key:
            return None
        row = self._db.connection.execute(
            """
            SELECT * FROM plate_permissions
            WHERE namespace = ? AND plate_key = ?;
            """,
            (namespace, plate_key),
        ).fetchone()
        return _row_to_permission(row) if row is not None else None

    def get_permission_by_id(self, permission_id: int) -> PlatePermissionRecord | None:
        row = self._db.connection.execute(
            "SELECT * FROM plate_permissions WHERE id = ?;",
            (int(permission_id),),
        ).fetchone()
        return _row_to_permission(row) if row is not None else None

    def list_permissions(
        self,
        *,
        namespace: str | None = None,
        search: str | None = None,
        enabled: bool | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[PlatePermissionRecord]:
        """Filtrirani i ograničeni pregled prava s potpuno parametriziranim SQL-om."""
        if limit <= 0 or limit > MAX_PAGE_LIMIT:
            raise ValueError(f"limit mora biti u rasponu [1, {MAX_PAGE_LIMIT}], dobiveno {limit}.")
        if offset < 0:
            raise ValueError("offset ne smije biti negativan.")

        clauses: list[str] = []
        params: list[Any] = []

        if namespace is not None:
            clauses.append("namespace = ?")
            params.append(namespace)
        if enabled is not None:
            clauses.append("enabled = ?")
            params.append(1 if enabled else 0)
        if search is not None and search.strip():
            escaped = search.strip().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            like = f"%{escaped}%"
            clauses.append(
                "(plate_key LIKE ? ESCAPE '\\' OR display_text LIKE ? ESCAPE '\\' "
                "OR owner_label LIKE ? ESCAPE '\\' OR notes LIKE ? ESCAPE '\\')"
            )
            params.extend([like, like, like, like])

        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = (
            f"SELECT * FROM plate_permissions {where_sql} "
            "ORDER BY enabled DESC, updated_at_ms DESC, id DESC "
            "LIMIT ? OFFSET ?;"
        )
        params.extend([int(limit), int(offset)])
        rows = self._db.connection.execute(sql, tuple(params)).fetchall()
        return [_row_to_permission(r) for r in rows]

    def insert_permission(
        self,
        conn: sqlite3.Connection,
        *,
        namespace: str,
        plate_key: str,
        display_text: str,
        owner_label: str,
        notes: str,
        enabled: bool,
        valid_from_ms: int | None,
        valid_until_ms: int | None,
        entry_allowed: bool,
        exit_allowed: bool,
        now_ms: int,
    ) -> PlatePermissionRecord:
        cur = conn.execute(
            """
            INSERT INTO plate_permissions(
                namespace, plate_key, display_text, owner_label, notes,
                enabled, valid_from_ms, valid_until_ms,
                entry_allowed, exit_allowed, revision, created_at_ms, updated_at_ms
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?);
            """,
            (
                namespace,
                plate_key,
                display_text,
                owner_label,
                notes,
                1 if enabled else 0,
                valid_from_ms,
                valid_until_ms,
                1 if entry_allowed else 0,
                1 if exit_allowed else 0,
                now_ms,
                now_ms,
            ),
        )
        new_id = int(cur.lastrowid)
        row = conn.execute("SELECT * FROM plate_permissions WHERE id = ?;", (new_id,)).fetchone()
        assert row is not None
        return _row_to_permission(row)

    def update_permission(
        self,
        conn: sqlite3.Connection,
        *,
        permission_id: int,
        display_text: str,
        owner_label: str,
        notes: str,
        enabled: bool,
        valid_from_ms: int | None,
        valid_until_ms: int | None,
        entry_allowed: bool,
        exit_allowed: bool,
        expected_revision: int,
        now_ms: int,
    ) -> PlatePermissionRecord:
        cur = conn.execute(
            """
            UPDATE plate_permissions
            SET display_text = ?,
                owner_label = ?,
                notes = ?,
                enabled = ?,
                valid_from_ms = ?,
                valid_until_ms = ?,
                entry_allowed = ?,
                exit_allowed = ?,
                revision = revision + 1,
                updated_at_ms = ?
            WHERE id = ? AND revision = ?;
            """,
            (
                display_text,
                owner_label,
                notes,
                1 if enabled else 0,
                valid_from_ms,
                valid_until_ms,
                1 if entry_allowed else 0,
                1 if exit_allowed else 0,
                now_ms,
                int(permission_id),
                int(expected_revision),
            ),
        )
        if cur.rowcount != 1:
            raise RuntimeError(
                f"Ažuriranje dopuštenja #{permission_id} nije uspjelo (očekivana revizija {expected_revision})."
            )
        row = conn.execute("SELECT * FROM plate_permissions WHERE id = ?;", (int(permission_id),)).fetchone()
        assert row is not None
        return _row_to_permission(row)

    def append_audit_log(
        self,
        conn: sqlite3.Connection,
        *,
        action: str,
        entity_type: str,
        entity_id: str,
        before: dict[str, Any] | None,
        after: dict[str, Any] | None,
        reason: str,
        created_at_ms: int,
    ) -> int:
        cur = conn.execute(
            """
            INSERT INTO audit_log(action, entity_type, entity_id, before_json, after_json, reason, created_at_ms)
            VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            (
                action,
                entity_type,
                str(entity_id),
                json.dumps(before, ensure_ascii=False, sort_keys=True) if before is not None else None,
                json.dumps(after, ensure_ascii=False, sort_keys=True) if after is not None else None,
                reason,
                int(created_at_ms),
            ),
        )
        return int(cur.lastrowid)

    def list_audit_log(
        self,
        *,
        entity_type: str | None = None,
        entity_id: str | None = None,
        limit: int = 100,
    ) -> list[dict[str, Any]]:
        if limit <= 0 or limit > MAX_PAGE_LIMIT:
            raise ValueError(f"limit mora biti u rasponu [1, {MAX_PAGE_LIMIT}].")
        clauses: list[str] = []
        params: list[Any] = []
        if entity_type is not None:
            clauses.append("entity_type = ?")
            params.append(entity_type)
        if entity_id is not None:
            clauses.append("entity_id = ?")
            params.append(str(entity_id))
        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT * FROM audit_log {where_sql} ORDER BY id DESC LIMIT ?;"
        params.append(int(limit))
        rows = self._db.connection.execute(sql, tuple(params)).fetchall()
        return [
            {
                "id": int(r["id"]),
                "action": str(r["action"]),
                "entity_type": str(r["entity_type"]),
                "entity_id": str(r["entity_id"]),
                "before": json.loads(r["before_json"]) if r["before_json"] is not None else None,
                "after": json.loads(r["after_json"]) if r["after_json"] is not None else None,
                "reason": str(r["reason"]),
                "created_at_ms": int(r["created_at_ms"]),
            }
            for r in rows
        ]


@dataclass(frozen=True)
class AccessEventRecord:
    id: str
    episode_key: str
    observation_id: str | None
    permission_id: int | None
    permission_revision: int | None
    plate_key: str | None
    namespace: str
    direction: str
    decision: str
    reason: str
    occurred_at_ms: int
    run_id: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BarrierCommandRecord:
    id: str
    access_event_id: str
    state: str
    created_at_ms: int
    sent_at_ms: int | None
    ack_at_ms: int | None
    completed_at_ms: int | None
    attempts: int
    error: str | None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PassageRecord:
    id: str
    barrier_command_id: str
    direction: str
    confirmed_at_ms: int
    origin: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class VisitRecord:
    id: str
    namespace: str
    plate_key: str
    entry_passage_id: str | None
    exit_passage_id: str | None
    entry_at_ms: int
    exit_at_ms: int | None
    duration_s: float | None
    status: str
    notes: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _row_to_event(r: sqlite3.Row) -> AccessEventRecord:
    return AccessEventRecord(
        id=str(r["id"]),
        episode_key=str(r["episode_key"]),
        observation_id=str(r["observation_id"]) if r["observation_id"] is not None else None,
        permission_id=int(r["permission_id"]) if r["permission_id"] is not None else None,
        permission_revision=int(r["permission_revision"]) if r["permission_revision"] is not None else None,
        plate_key=str(r["plate_key"]) if r["plate_key"] is not None else None,
        namespace=str(r["namespace"]),
        direction=str(r["direction"]),
        decision=str(r["decision"]),
        reason=str(r["reason"]),
        occurred_at_ms=int(r["occurred_at_ms"]),
        run_id=str(r["run_id"]),
    )


def _row_to_command(r: sqlite3.Row) -> BarrierCommandRecord:
    return BarrierCommandRecord(
        id=str(r["id"]),
        access_event_id=str(r["access_event_id"]),
        state=str(r["state"]),
        created_at_ms=int(r["created_at_ms"]),
        sent_at_ms=int(r["sent_at_ms"]) if r["sent_at_ms"] is not None else None,
        ack_at_ms=int(r["ack_at_ms"]) if r["ack_at_ms"] is not None else None,
        completed_at_ms=int(r["completed_at_ms"]) if r["completed_at_ms"] is not None else None,
        attempts=int(r["attempts"]),
        error=str(r["error"]) if r["error"] is not None else None,
    )


def _row_to_passage(r: sqlite3.Row) -> PassageRecord:
    return PassageRecord(
        id=str(r["id"]),
        barrier_command_id=str(r["barrier_command_id"]),
        direction=str(r["direction"]),
        confirmed_at_ms=int(r["confirmed_at_ms"]),
        origin=str(r["origin"]),
    )


def _row_to_visit(r: sqlite3.Row) -> VisitRecord:
    return VisitRecord(
        id=str(r["id"]),
        namespace=str(r["namespace"]),
        plate_key=str(r["plate_key"]),
        entry_passage_id=str(r["entry_passage_id"]) if r["entry_passage_id"] is not None else None,
        exit_passage_id=str(r["exit_passage_id"]) if r["exit_passage_id"] is not None else None,
        entry_at_ms=int(r["entry_at_ms"]),
        exit_at_ms=int(r["exit_at_ms"]) if r["exit_at_ms"] is not None else None,
        duration_s=float(r["duration_s"]) if r["duration_s"] is not None else None,
        status=str(r["status"]),
        notes=str(r["notes"]),
    )


class EventAndOutboxRepository:
    """Repozitorij za run_metadata, observations, access_events i barrier_commands."""

    def __init__(self, db: Database) -> None:
        self._db = db

    def ensure_run_metadata(
        self,
        conn: sqlite3.Connection,
        *,
        run_id: str,
        started_at_ms: int,
        app_version: str,
        config_hash: str,
        source_type: str,
        model_manifest_hash: str | None = None,
        git_commit: str | None = None,
    ) -> None:
        conn.execute(
            """
            INSERT OR IGNORE INTO run_metadata(
                run_id, started_at_ms, app_version, model_manifest_hash, config_hash, source_type, git_commit
            ) VALUES (?, ?, ?, ?, ?, ?, ?);
            """,
            (run_id, int(started_at_ms), app_version, model_manifest_hash, config_hash, source_type, git_commit),
        )

    def insert_observation(
        self,
        conn: sqlite3.Connection,
        *,
        observation_id: str,
        source_id: str,
        source_epoch: str,
        frame_id: int,
        captured_monotonic_ns: int,
        captured_at_ms: int,
        raw_text: str | None,
        plate_key: str | None,
        profile: str,
        bbox_xyxy: tuple[int, int, int, int],
        detection_score: float,
        ocr_score: float | None,
        char_scores: tuple[float, ...] | None,
        valid_format: bool,
        quality_flags: tuple[str, ...],
        evidence_crop_path: str | None = None,
    ) -> None:
        conn.execute(
            """
            INSERT OR IGNORE INTO observations(
                id, source_id, source_epoch, frame_id, captured_monotonic_ns, captured_at_ms,
                raw_text, plate_key, profile, bbox_x1, bbox_y1, bbox_x2, bbox_y2,
                detection_score, ocr_score, char_scores_json, valid_format, quality_flags_json, evidence_crop_path
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                observation_id,
                source_id,
                source_epoch,
                int(frame_id),
                int(captured_monotonic_ns),
                int(captured_at_ms),
                raw_text,
                plate_key,
                profile,
                int(bbox_xyxy[0]),
                int(bbox_xyxy[1]),
                int(bbox_xyxy[2]),
                int(bbox_xyxy[3]),
                float(detection_score),
                float(ocr_score) if ocr_score is not None else None,
                json.dumps(list(char_scores)) if char_scores is not None else None,
                1 if valid_format else 0,
                json.dumps(list(quality_flags), ensure_ascii=False),
                evidence_crop_path,
            ),
        )

    def get_event_by_episode_key(self, episode_key: str) -> AccessEventRecord | None:
        row = self._db.connection.execute(
            "SELECT * FROM access_events WHERE episode_key = ?;",
            (episode_key,),
        ).fetchone()
        return _row_to_event(row) if row is not None else None

    def get_event_by_id(self, event_id: str) -> AccessEventRecord | None:
        row = self._db.connection.execute(
            "SELECT * FROM access_events WHERE id = ?;",
            (event_id,),
        ).fetchone()
        return _row_to_event(row) if row is not None else None

    def insert_access_event(
        self,
        conn: sqlite3.Connection,
        *,
        event_id: str,
        episode_key: str,
        observation_id: str | None,
        permission_id: int | None,
        permission_revision: int | None,
        plate_key: str | None,
        namespace: str,
        direction: str,
        decision: str,
        reason: str,
        occurred_at_ms: int,
        run_id: str,
    ) -> AccessEventRecord:
        conn.execute(
            """
            INSERT INTO access_events(
                id, episode_key, observation_id, permission_id, permission_revision,
                plate_key, namespace, direction, decision, reason, occurred_at_ms, run_id
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
            """,
            (
                event_id,
                episode_key,
                observation_id,
                permission_id,
                permission_revision,
                plate_key,
                namespace,
                direction,
                decision,
                reason,
                int(occurred_at_ms),
                run_id,
            ),
        )
        row = conn.execute("SELECT * FROM access_events WHERE id = ?;", (event_id,)).fetchone()
        assert row is not None
        return _row_to_event(row)

    def list_events(
        self,
        *,
        namespace: str | None = None,
        plate_search: str | None = None,
        decision: str | None = None,
        direction: str | None = None,
        from_utc_ms: int | None = None,
        to_utc_ms: int | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[AccessEventRecord]:
        if limit <= 0 or limit > MAX_PAGE_LIMIT:
            raise ValueError(f"limit mora biti u rasponu [1, {MAX_PAGE_LIMIT}].")
        if offset < 0:
            raise ValueError("offset ne smije biti negativan.")
        clauses: list[str] = []
        params: list[Any] = []
        if namespace is not None:
            clauses.append("namespace = ?")
            params.append(namespace)
        if decision is not None:
            clauses.append("decision = ?")
            params.append(decision)
        if direction is not None:
            clauses.append("direction = ?")
            params.append(direction)
        if from_utc_ms is not None:
            clauses.append("occurred_at_ms >= ?")
            params.append(int(from_utc_ms))
        if to_utc_ms is not None:
            clauses.append("occurred_at_ms <= ?")
            params.append(int(to_utc_ms))
        if plate_search is not None and plate_search.strip():
            esc = plate_search.strip().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            clauses.append("(plate_key LIKE ? ESCAPE '\\' OR reason LIKE ? ESCAPE '\\')")
            params.extend([f"%{esc}%", f"%{esc}%"])
        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = (
            f"SELECT * FROM access_events {where_sql} "
            "ORDER BY occurred_at_ms DESC, rowid DESC LIMIT ? OFFSET ?;"
        )
        params.extend([int(limit), int(offset)])
        rows = self._db.connection.execute(sql, tuple(params)).fetchall()
        return [_row_to_event(r) for r in rows]

    def list_events_with_commands(
        self,
        *,
        namespace: str | None = None,
        plate_search: str | None = None,
        decision: str | None = None,
        direction: str | None = None,
        from_utc_ms: int | None = None,
        to_utc_ms: int | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[dict[str, Any]]:
        """Parametrizirani pregled događaja povezanih sa stanjem izlazne naredbe rampe (UIEVENT-001)."""
        if limit <= 0 or limit > MAX_PAGE_LIMIT:
            raise ValueError(f"limit mora biti u rasponu [1, {MAX_PAGE_LIMIT}].")
        if offset < 0:
            raise ValueError("offset ne smije biti negativan.")
        clauses: list[str] = []
        params: list[Any] = []
        if namespace is not None:
            clauses.append("e.namespace = ?")
            params.append(namespace)
        if decision is not None:
            clauses.append("e.decision = ?")
            params.append(decision)
        if direction is not None:
            clauses.append("e.direction = ?")
            params.append(direction)
        if from_utc_ms is not None:
            clauses.append("e.occurred_at_ms >= ?")
            params.append(int(from_utc_ms))
        if to_utc_ms is not None:
            clauses.append("e.occurred_at_ms <= ?")
            params.append(int(to_utc_ms))
        if plate_search is not None and plate_search.strip():
            esc = plate_search.strip().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            clauses.append("(e.plate_key LIKE ? ESCAPE '\\' OR e.reason LIKE ? ESCAPE '\\')")
            params.extend([f"%{esc}%", f"%{esc}%"])
        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = (
            "SELECT e.*, bc.id AS command_id, bc.state AS command_state, bc.error AS command_error "
            "FROM access_events e "
            "LEFT JOIN barrier_commands bc ON bc.access_event_id = e.id "
            f"{where_sql} "
            "ORDER BY e.occurred_at_ms DESC, e.rowid DESC LIMIT ? OFFSET ?;"
        )
        params.extend([int(limit), int(offset)])
        rows = self._db.connection.execute(sql, tuple(params)).fetchall()
        return [
            {
                "id": str(r["id"]),
                "episode_key": str(r["episode_key"]),
                "observation_id": str(r["observation_id"]) if r["observation_id"] is not None else None,
                "permission_id": int(r["permission_id"]) if r["permission_id"] is not None else None,
                "permission_revision": int(r["permission_revision"]) if r["permission_revision"] is not None else None,
                "plate_key": str(r["plate_key"]) if r["plate_key"] is not None else None,
                "namespace": str(r["namespace"]),
                "direction": str(r["direction"]),
                "decision": str(r["decision"]),
                "reason": str(r["reason"]),
                "occurred_at_ms": int(r["occurred_at_ms"]),
                "run_id": str(r["run_id"]),
                "command_id": str(r["command_id"]) if r["command_id"] is not None else None,
                "command_state": str(r["command_state"]) if r["command_state"] is not None else None,
                "command_error": str(r["command_error"]) if r["command_error"] is not None else None,
            }
            for r in rows
        ]

    def insert_barrier_command(
        self,
        conn: sqlite3.Connection,
        *,
        command_id: str,
        access_event_id: str,
        created_at_ms: int,
        state: str = "PENDING",
    ) -> BarrierCommandRecord:
        conn.execute(
            """
            INSERT INTO barrier_commands(id, access_event_id, state, created_at_ms, attempts)
            VALUES (?, ?, ?, ?, 0);
            """,
            (command_id, access_event_id, state, int(created_at_ms)),
        )
        row = conn.execute("SELECT * FROM barrier_commands WHERE id = ?;", (command_id,)).fetchone()
        assert row is not None
        return _row_to_command(row)

    def get_command_by_id(self, command_id: str) -> BarrierCommandRecord | None:
        row = self._db.connection.execute(
            "SELECT * FROM barrier_commands WHERE id = ?;",
            (command_id,),
        ).fetchone()
        return _row_to_command(row) if row is not None else None

    def get_command_by_event_id(self, access_event_id: str) -> BarrierCommandRecord | None:
        row = self._db.connection.execute(
            "SELECT * FROM barrier_commands WHERE access_event_id = ?;",
            (access_event_id,),
        ).fetchone()
        return _row_to_command(row) if row is not None else None

    def update_command_state(
        self,
        conn: sqlite3.Connection,
        *,
        command_id: str,
        state: str,
        sent_at_ms: int | None = None,
        ack_at_ms: int | None = None,
        completed_at_ms: int | None = None,
        increment_attempts: bool = False,
        error: str | None = None,
    ) -> BarrierCommandRecord:
        conn.execute(
            """
            UPDATE barrier_commands
            SET state = ?,
                sent_at_ms = COALESCE(?, sent_at_ms),
                ack_at_ms = COALESCE(?, ack_at_ms),
                completed_at_ms = COALESCE(?, completed_at_ms),
                attempts = attempts + ?,
                error = ?
            WHERE id = ?;
            """,
            (
                state,
                sent_at_ms,
                ack_at_ms,
                completed_at_ms,
                1 if increment_attempts else 0,
                error,
                command_id,
            ),
        )
        row = conn.execute("SELECT * FROM barrier_commands WHERE id = ?;", (command_id,)).fetchone()
        assert row is not None
        return _row_to_command(row)

    def list_commands_by_states(self, states: tuple[str, ...]) -> list[BarrierCommandRecord]:
        placeholders = ",".join("?" for _ in states)
        rows = self._db.connection.execute(
            f"SELECT * FROM barrier_commands WHERE state IN ({placeholders}) ORDER BY created_at_ms ASC;",
            states,
        ).fetchall()
        return [_row_to_command(r) for r in rows]


class VisitRepository:
    """Repozitorij za passages i visits (VISIT-001)."""

    def __init__(self, db: Database) -> None:
        self._db = db

    def get_open_visit(self, namespace: str, plate_key: str) -> VisitRecord | None:
        """Dohvaća jedini mogući otvoreni boravak za točan par (namespace, plate_key)."""
        if not namespace or not plate_key:
            return None
        row = self._db.connection.execute(
            """
            SELECT * FROM visits
            WHERE namespace = ? AND plate_key = ? AND exit_at_ms IS NULL AND status = 'OPEN';
            """,
            (namespace, plate_key),
        ).fetchone()
        return _row_to_visit(row) if row is not None else None

    def get_visit_by_id(self, visit_id: str) -> VisitRecord | None:
        row = self._db.connection.execute(
            "SELECT * FROM visits WHERE id = ?;",
            (visit_id,),
        ).fetchone()
        return _row_to_visit(row) if row is not None else None

    def list_visits(
        self,
        *,
        namespace: str | None = None,
        status: str | None = None,
        plate_search: str | None = None,
        limit: int = 100,
        offset: int = 0,
    ) -> list[VisitRecord]:
        if limit <= 0 or limit > MAX_PAGE_LIMIT:
            raise ValueError(f"limit mora biti u rasponu [1, {MAX_PAGE_LIMIT}].")
        if offset < 0:
            raise ValueError("offset ne smije biti negativan.")
        clauses: list[str] = []
        params: list[Any] = []
        if namespace is not None:
            clauses.append("namespace = ?")
            params.append(namespace)
        if status is not None:
            clauses.append("status = ?")
            params.append(status)
        if plate_search is not None and plate_search.strip():
            esc = plate_search.strip().replace("\\", "\\\\").replace("%", "\\%").replace("_", "\\_")
            clauses.append("plate_key LIKE ? ESCAPE '\\'")
            params.append(f"%{esc}%")
        where_sql = ("WHERE " + " AND ".join(clauses)) if clauses else ""
        sql = f"SELECT * FROM visits {where_sql} ORDER BY entry_at_ms DESC, rowid DESC LIMIT ? OFFSET ?;"
        params.extend([int(limit), int(offset)])
        rows = self._db.connection.execute(sql, tuple(params)).fetchall()
        return [_row_to_visit(r) for r in rows]

    def get_passage_by_command_id(self, barrier_command_id: str) -> PassageRecord | None:
        row = self._db.connection.execute(
            "SELECT * FROM passages WHERE barrier_command_id = ?;",
            (barrier_command_id,),
        ).fetchone()
        return _row_to_passage(row) if row is not None else None

    def insert_passage(
        self,
        conn: sqlite3.Connection,
        *,
        passage_id: str,
        barrier_command_id: str,
        direction: str,
        confirmed_at_ms: int,
        origin: str,
    ) -> PassageRecord:
        conn.execute(
            """
            INSERT INTO passages(id, barrier_command_id, direction, confirmed_at_ms, origin)
            VALUES (?, ?, ?, ?, ?);
            """,
            (passage_id, barrier_command_id, direction, int(confirmed_at_ms), origin),
        )
        row = conn.execute("SELECT * FROM passages WHERE id = ?;", (passage_id,)).fetchone()
        assert row is not None
        return _row_to_passage(row)

    def insert_open_visit(
        self,
        conn: sqlite3.Connection,
        *,
        visit_id: str,
        namespace: str,
        plate_key: str,
        entry_passage_id: str,
        entry_at_ms: int,
        notes: str = "",
    ) -> VisitRecord:
        conn.execute(
            """
            INSERT INTO visits(id, namespace, plate_key, entry_passage_id, entry_at_ms, status, notes)
            VALUES (?, ?, ?, ?, ?, 'OPEN', ?);
            """,
            (visit_id, namespace, plate_key, entry_passage_id, int(entry_at_ms), notes),
        )
        row = conn.execute("SELECT * FROM visits WHERE id = ?;", (visit_id,)).fetchone()
        assert row is not None
        return _row_to_visit(row)

    def close_visit(
        self,
        conn: sqlite3.Connection,
        *,
        visit_id: str,
        exit_passage_id: str | None,
        exit_at_ms: int,
        duration_s: float | None,
        status: str,
        notes: str = "",
    ) -> VisitRecord:
        conn.execute(
            """
            UPDATE visits
            SET exit_passage_id = ?,
                exit_at_ms = ?,
                duration_s = ?,
                status = ?,
                notes = CASE WHEN ? != '' THEN ? ELSE notes END
            WHERE id = ?;
            """,
            (exit_passage_id, int(exit_at_ms), duration_s, status, notes, notes, visit_id),
        )
        row = conn.execute("SELECT * FROM visits WHERE id = ?;", (visit_id,)).fetchone()
        assert row is not None
        return _row_to_visit(row)

