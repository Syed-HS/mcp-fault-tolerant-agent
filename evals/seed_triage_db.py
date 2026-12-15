from __future__ import annotations

import csv
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path


def seed_database(
    db_path: Path = Path("data/triage.db"),
    manifest_path: Path = Path("evals/image_batch_manifest.csv"),
    limit_scans: int = 30,
) -> None:
    if not db_path.exists():
        raise FileNotFoundError(f"Database not found: {db_path}. Run init_db.sql first.")
    if not manifest_path.exists():
        raise FileNotFoundError(f"Manifest not found: {manifest_path}. Run prepare_image_batch.py first.")

    with manifest_path.open("r", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))[:limit_scans]

    cohorts = ["screening_clinic_a", "screening_clinic_b", "teleophthalmology"]
    base_time = datetime(2026, 12, 1, 9, 0, 0, tzinfo=timezone.utc)

    conn = sqlite3.connect(db_path)
    conn.execute("PRAGMA foreign_keys = ON;")

    try:
        with conn:
            for idx, row in enumerate(rows, start=1):
                scan_id = (row.get("image_id") or f"img_{idx:03d}").strip()
                patient_id = f"PAT_{(idx - 1) // 2 + 1:03d}"
                cohort = cohorts[(idx - 1) % len(cohorts)]
                image_path = (row.get("file_path") or f"data/images_batch/{scan_id}.jpg").strip()
                captured_at = (base_time + timedelta(minutes=idx * 15)).isoformat()

                # Keep a subset ungraded/pending so T12/T16/T19/T20 have realistic rows
                if idx in {12, 20, 22, 25, 28, 29, 30}:
                    status = "pending_triage"
                elif idx in {4, 14, 19}:
                    status = "pending_review"
                else:
                    status = "triaged"

                conn.execute(
                    """
                    INSERT OR IGNORE INTO patients_or_scans
                        (scan_id, patient_id, cohort, image_path, captured_at, status)
                    VALUES (?, ?, ?, ?, ?, ?)
                    """,
                    (scan_id, patient_id, cohort, image_path, captured_at, status),
                )

                if status in {"triaged", "pending_review"}:
                    expected = (row.get("expected_label") or "").strip().lower()
                    if expected:
                        label = expected
                    elif idx in {4, 14, 19}:
                        label = "referable"
                    elif idx % 5 == 0:
                        label = "ungradable"
                    else:
                        label = "non_referable"

                    confidence = 0.58 if idx in {14, 19} else round(0.76 + ((idx * 7) % 20) * 0.01, 2)
                    latency_ms = round(140.0 + ((idx * 23) % 180), 2)
                    created_at = (base_time + timedelta(minutes=idx * 15, seconds=45)).isoformat()

                    conn.execute(
                        """
                        INSERT OR IGNORE INTO triage_results
                            (scan_id, patient_id, triage_label, confidence, model_version, latency_ms, created_at)
                        VALUES (?, ?, ?, ?, ?, ?, ?)
                        """,
                        (scan_id, patient_id, label, confidence, "triage-v1", latency_ms, created_at),
                    )

                if status == "pending_review":
                    priority = "high" if idx in {4, 19} else "medium"
                    reason = (
                        "Low grading confidence / borderline quality requiring secondary review"
                        if idx == 19
                        else "Flagged referable or quality-borderline scan in initial screening"
                    )
                    queued_at = (base_time + timedelta(minutes=idx * 15, seconds=90)).isoformat()
                    conn.execute(
                        """
                        INSERT OR IGNORE INTO review_queue
                            (scan_id, priority, reason, approved, status, created_at)
                        VALUES (?, ?, ?, 0, 'queued', ?)
                        """,
                        (scan_id, priority, reason, queued_at),
                    )

        counts = {
            "patients_or_scans": conn.execute("SELECT COUNT(*) FROM patients_or_scans").fetchone()[0],
            "triage_results": conn.execute("SELECT COUNT(*) FROM triage_results").fetchone()[0],
            "review_queue": conn.execute("SELECT COUNT(*) FROM review_queue").fetchone()[0],
        }
        print("Seeded data/triage.db successfully:", counts)
    finally:
        conn.close()


if __name__ == "__main__":
    seed_database()
