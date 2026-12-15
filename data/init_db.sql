PRAGMA foreign_keys = ON;

CREATE TABLE IF NOT EXISTS patients_or_scans (
    scan_id TEXT PRIMARY KEY,
    patient_id TEXT NOT NULL,
    cohort TEXT NOT NULL DEFAULT 'general',
    image_path TEXT NOT NULL,
    captured_at TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending_triage'
        CHECK (status IN ('pending_triage', 'triaged', 'pending_review', 'archived'))
);

CREATE TABLE IF NOT EXISTS triage_results (
    triage_id INTEGER PRIMARY KEY AUTOINCREMENT,
    scan_id TEXT NOT NULL UNIQUE,
    patient_id TEXT NOT NULL,
    triage_label TEXT NOT NULL,
    confidence REAL NOT NULL CHECK (confidence >= 0.0 AND confidence <= 1.0),
    model_version TEXT NOT NULL,
    latency_ms REAL NOT NULL DEFAULT 0.0,
    created_at TEXT NOT NULL,
    FOREIGN KEY (scan_id) REFERENCES patients_or_scans(scan_id) ON DELETE CASCADE
);

CREATE TABLE IF NOT EXISTS review_queue (
    queue_id INTEGER PRIMARY KEY AUTOINCREMENT,
    scan_id TEXT NOT NULL,
    priority TEXT NOT NULL CHECK (priority IN ('low', 'medium', 'high')),
    reason TEXT NOT NULL,
    approved INTEGER NOT NULL DEFAULT 0 CHECK (approved IN (0, 1)),
    status TEXT NOT NULL DEFAULT 'queued'
        CHECK (status IN ('queued', 'in_review', 'resolved', 'blocked')),
    created_at TEXT NOT NULL,
    FOREIGN KEY (scan_id) REFERENCES patients_or_scans(scan_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_scans_patient ON patients_or_scans(patient_id);
CREATE INDEX IF NOT EXISTS idx_scans_status ON patients_or_scans(status);
CREATE INDEX IF NOT EXISTS idx_triage_label ON triage_results(triage_label);
CREATE INDEX IF NOT EXISTS idx_review_status_priority ON review_queue(status, priority);
