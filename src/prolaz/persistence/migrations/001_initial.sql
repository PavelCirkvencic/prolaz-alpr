-- Početna shema baze podataka Prolaz · ALPR laboratorij (SDD §14, DB-003..011)
-- Sve vremenske oznake pohranjene su kao UTC cijeli broj milisekundi od Unix epohe.

CREATE TABLE plate_permissions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    namespace TEXT NOT NULL CHECK (length(trim(namespace)) > 0),
    plate_key TEXT NOT NULL CHECK (length(trim(plate_key)) > 0),
    display_text TEXT NOT NULL CHECK (length(trim(display_text)) > 0),
    owner_label TEXT NOT NULL DEFAULT '',
    notes TEXT NOT NULL DEFAULT '',
    enabled INTEGER NOT NULL DEFAULT 1 CHECK (enabled IN (0, 1)),
    valid_from_ms INTEGER NULL,
    valid_until_ms INTEGER NULL,
    entry_allowed INTEGER NOT NULL DEFAULT 1 CHECK (entry_allowed IN (0, 1)),
    exit_allowed INTEGER NOT NULL DEFAULT 1 CHECK (exit_allowed IN (0, 1)),
    revision INTEGER NOT NULL DEFAULT 1 CHECK (revision >= 1),
    created_at_ms INTEGER NOT NULL,
    updated_at_ms INTEGER NOT NULL,
    CHECK (
        valid_from_ms IS NULL
        OR valid_until_ms IS NULL
        OR valid_until_ms > valid_from_ms
    )
);

CREATE UNIQUE INDEX ux_permission_plate
ON plate_permissions(namespace, plate_key);

CREATE TABLE observations (
    id TEXT PRIMARY KEY,
    source_id TEXT NOT NULL,
    source_epoch TEXT NOT NULL,
    frame_id INTEGER NOT NULL CHECK (frame_id >= 0),
    captured_monotonic_ns INTEGER NOT NULL,
    captured_at_ms INTEGER NOT NULL,
    raw_text TEXT NULL,
    plate_key TEXT NULL,
    profile TEXT NOT NULL,
    bbox_x1 INTEGER NOT NULL,
    bbox_y1 INTEGER NOT NULL,
    bbox_x2 INTEGER NOT NULL,
    bbox_y2 INTEGER NOT NULL,
    detection_score REAL NOT NULL,
    ocr_score REAL NULL,
    char_scores_json TEXT NULL,
    valid_format INTEGER NOT NULL CHECK (valid_format IN (0, 1)),
    quality_flags_json TEXT NOT NULL DEFAULT '[]',
    evidence_crop_path TEXT NULL,
    CHECK (bbox_x2 > bbox_x1 AND bbox_y2 > bbox_y1)
);

CREATE TABLE run_metadata (
    run_id TEXT PRIMARY KEY,
    started_at_ms INTEGER NOT NULL,
    app_version TEXT NOT NULL,
    model_manifest_hash TEXT NULL,
    config_hash TEXT NOT NULL,
    source_type TEXT NOT NULL,
    git_commit TEXT NULL
);

CREATE TABLE access_events (
    id TEXT PRIMARY KEY,
    episode_key TEXT NOT NULL,
    observation_id TEXT NULL REFERENCES observations(id) ON DELETE RESTRICT,
    permission_id INTEGER NULL REFERENCES plate_permissions(id) ON DELETE RESTRICT,
    permission_revision INTEGER NULL,
    plate_key TEXT NULL,
    namespace TEXT NOT NULL,
    direction TEXT NOT NULL CHECK (direction IN ('ENTRY', 'EXIT')),
    decision TEXT NOT NULL CHECK (
        decision IN (
            'NO_PLATE',
            'UNREADABLE',
            'STABILIZING',
            'UNKNOWN',
            'BLOCKED',
            'EXPIRED',
            'AMBIGUOUS',
            'ALLOWED',
            'SYSTEM_ERROR',
            'MANUAL_OVERRIDE'
        )
    ),
    reason TEXT NOT NULL,
    occurred_at_ms INTEGER NOT NULL,
    run_id TEXT NOT NULL REFERENCES run_metadata(run_id) ON DELETE RESTRICT
);

CREATE UNIQUE INDEX ux_access_episode
ON access_events(episode_key);

CREATE TABLE barrier_commands (
    id TEXT PRIMARY KEY,
    access_event_id TEXT NOT NULL REFERENCES access_events(id) ON DELETE RESTRICT,
    state TEXT NOT NULL CHECK (
        state IN (
            'PENDING',
            'SENT',
            'OPEN_ACK',
            'COMPLETED',
            'NO_PASSAGE',
            'FAILED',
            'INTERRUPTED',
            'STALE_ON_RESTART'
        )
    ),
    created_at_ms INTEGER NOT NULL,
    sent_at_ms INTEGER NULL,
    ack_at_ms INTEGER NULL,
    completed_at_ms INTEGER NULL,
    attempts INTEGER NOT NULL DEFAULT 0 CHECK (attempts >= 0),
    error TEXT NULL
);

CREATE UNIQUE INDEX ux_command_event
ON barrier_commands(access_event_id);

CREATE TABLE passages (
    id TEXT PRIMARY KEY,
    barrier_command_id TEXT NOT NULL REFERENCES barrier_commands(id) ON DELETE RESTRICT,
    direction TEXT NOT NULL CHECK (direction IN ('ENTRY', 'EXIT')),
    confirmed_at_ms INTEGER NOT NULL,
    origin TEXT NOT NULL CHECK (
        origin IN ('SIMULATED', 'MANUAL', 'UI_SIMULATED', 'CLI_SIMULATED', 'TEST_SIMULATED')
    )
);

CREATE UNIQUE INDEX ux_passage_command
ON passages(barrier_command_id);

CREATE TABLE visits (
    id TEXT PRIMARY KEY,
    namespace TEXT NOT NULL,
    plate_key TEXT NOT NULL,
    entry_passage_id TEXT NULL REFERENCES passages(id) ON DELETE RESTRICT,
    exit_passage_id TEXT NULL REFERENCES passages(id) ON DELETE RESTRICT,
    entry_at_ms INTEGER NOT NULL,
    exit_at_ms INTEGER NULL,
    duration_s REAL NULL,
    status TEXT NOT NULL CHECK (
        status IN ('OPEN', 'CLOSED', 'MANUAL_CORRECTION', 'CLOCK_ANOMALY')
    ),
    notes TEXT NOT NULL DEFAULT '',
    CHECK (
        status != 'CLOSED'
        OR (
            exit_at_ms IS NOT NULL
            AND exit_at_ms >= entry_at_ms
            AND duration_s IS NOT NULL
            AND duration_s >= 0.0
        )
    ),
    CHECK (
        status != 'OPEN'
        OR (exit_at_ms IS NULL AND duration_s IS NULL)
    )
);

CREATE UNIQUE INDEX ux_open_visit
ON visits(namespace, plate_key)
WHERE exit_at_ms IS NULL AND status = 'OPEN';

CREATE TABLE audit_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    action TEXT NOT NULL,
    entity_type TEXT NOT NULL,
    entity_id TEXT NOT NULL,
    before_json TEXT NULL,
    after_json TEXT NULL,
    reason TEXT NOT NULL DEFAULT '',
    created_at_ms INTEGER NOT NULL
);

CREATE INDEX ix_events_time ON access_events(occurred_at_ms);
CREATE INDEX ix_events_plate ON access_events(namespace, plate_key, occurred_at_ms);
CREATE INDEX ix_visits_plate ON visits(namespace, plate_key, entry_at_ms);
CREATE INDEX ix_audit_entity ON audit_log(entity_type, entity_id, created_at_ms);
