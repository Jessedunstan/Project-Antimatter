"""Persistent SQLite job queue for Antimatter's Background Worker."""

from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

from antimatter.worker.models import BackgroundJob, JobKind, JobStatus


class SqliteJobQueue:
    """Thread-safe persistent FIFO/priority job queue backed by SQLite."""

    def __init__(self, db_path: Union[str, Path] = ":memory:"):
        self.db_path = ":memory:" if str(db_path) == ":memory:" else str(Path(db_path).resolve())
        self._lock = threading.RLock()
        self._conn: Optional[sqlite3.Connection] = None
        self._init_db()

    def _get_conn(self) -> sqlite3.Connection:
        if self._conn is None:
            if self.db_path != ":memory:":
                Path(self.db_path).parent.mkdir(parents=True, exist_ok=True)
            conn = sqlite3.connect(self.db_path, check_same_thread=False)
            conn.row_factory = sqlite3.Row
            if self.db_path != ":memory:":
                conn.execute("PRAGMA journal_mode=WAL;")
            conn.execute("PRAGMA busy_timeout=5000;")
            self._conn = conn
        return self._conn

    def _init_db(self) -> None:
        with self._lock:
            conn = self._get_conn()
            with conn:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS background_jobs (
                        id TEXT PRIMARY KEY,
                        name TEXT NOT NULL,
                        kind TEXT NOT NULL,
                        payload_json TEXT NOT NULL,
                        status TEXT NOT NULL,
                        priority INTEGER NOT NULL DEFAULT 100,
                        created_at REAL NOT NULL,
                        started_at REAL,
                        finished_at REAL,
                        output_log TEXT NOT NULL DEFAULT '',
                        error_message TEXT,
                        tokens_saved_estimate INTEGER NOT NULL DEFAULT 0
                    );
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_jobs_status_prio ON background_jobs(status, priority, created_at);"
                )

    @staticmethod
    def _row_to_job(row: sqlite3.Row) -> BackgroundJob:
        return BackgroundJob(
            id=row["id"],
            name=row["name"],
            kind=JobKind(row["kind"]),
            payload=json.loads(row["payload_json"]) if row["payload_json"] else {},
            status=JobStatus(row["status"]),
            priority=row["priority"],
            created_at=row["created_at"],
            started_at=row["started_at"],
            finished_at=row["finished_at"],
            output_log=row["output_log"] or "",
            error_message=row["error_message"],
            tokens_saved_estimate=row["tokens_saved_estimate"] or 0,
        )

    def enqueue(
        self,
        name: str,
        kind: Union[JobKind, str],
        payload: Optional[Dict[str, Any]] = None,
        priority: int = 100,
        tokens_saved_estimate: Optional[int] = None,
        job_id: Optional[str] = None,
    ) -> BackgroundJob:
        """Insert a new pending background job into SQLite."""
        job_kind = JobKind(kind)
        jid = job_id or f"job_{int(time.time())}_{uuid.uuid4().hex[:6]}"
        now = time.time()
        default_tokens = 2500 if job_kind == JobKind.DETERMINISTIC_CMD else 6000
        est_tokens = default_tokens if tokens_saved_estimate is None else int(tokens_saved_estimate)
        payload_dict = payload or {}

        with self._lock:
            conn = self._get_conn()
            with conn:
                conn.execute(
                    """
                    INSERT INTO background_jobs (
                        id, name, kind, payload_json, status, priority,
                        created_at, output_log, tokens_saved_estimate
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, '', ?);
                    """,
                    (
                        jid,
                        name,
                        job_kind.value,
                        json.dumps(payload_dict),
                        JobStatus.PENDING.value,
                        int(priority),
                        now,
                        est_tokens,
                    ),
                )
            return self.get_job(jid)  # type: ignore[return-value]

    def claim_next(self, allow_llm: bool = True) -> Optional[BackgroundJob]:
        """Atomically claim the highest-priority pending job eligible to run."""
        with self._lock:
            conn = self._get_conn()
            with conn:
                if allow_llm:
                    row = conn.execute(
                        """
                        SELECT * FROM background_jobs
                        WHERE status = ?
                        ORDER BY priority ASC, created_at ASC
                        LIMIT 1;
                        """,
                        (JobStatus.PENDING.value,),
                    ).fetchone()
                else:
                    row = conn.execute(
                        """
                        SELECT * FROM background_jobs
                        WHERE status = ? AND kind = ?
                        ORDER BY priority ASC, created_at ASC
                        LIMIT 1;
                        """,
                        (JobStatus.PENDING.value, JobKind.DETERMINISTIC_CMD.value),
                    ).fetchone()

                if row is None:
                    return None

                now = time.time()
                conn.execute(
                    """
                    UPDATE background_jobs
                    SET status = ?, started_at = ?
                    WHERE id = ?;
                    """,
                    (JobStatus.RUNNING.value, now, row["id"]),
                )
                return self.get_job(row["id"])

    def complete_job(
        self,
        job_id: str,
        output_log: str = "",
        tokens_saved_estimate: Optional[int] = None,
    ) -> Optional[BackgroundJob]:
        """Mark a job completed and persist final logs/token savings."""
        with self._lock:
            conn = self._get_conn()
            with conn:
                now = time.time()
                if tokens_saved_estimate is not None:
                    conn.execute(
                        """
                        UPDATE background_jobs
                        SET status = ?, finished_at = ?, output_log = ?, tokens_saved_estimate = ?
                        WHERE id = ?;
                        """,
                        (JobStatus.COMPLETED.value, now, output_log, int(tokens_saved_estimate), job_id),
                    )
                else:
                    conn.execute(
                        """
                        UPDATE background_jobs
                        SET status = ?, finished_at = ?, output_log = ?
                        WHERE id = ?;
                        """,
                        (JobStatus.COMPLETED.value, now, output_log, job_id),
                    )
            return self.get_job(job_id)

    def fail_job(
        self,
        job_id: str,
        error_message: str,
        output_log: str = "",
    ) -> Optional[BackgroundJob]:
        """Mark a job failed with diagnostic error details."""
        with self._lock:
            conn = self._get_conn()
            with conn:
                now = time.time()
                conn.execute(
                    """
                    UPDATE background_jobs
                    SET status = ?, finished_at = ?, error_message = ?, output_log = ?
                    WHERE id = ?;
                    """,
                    (JobStatus.FAILED.value, now, error_message, output_log, job_id),
                )
            return self.get_job(job_id)

    def requeue_job(self, job_id: str, reason: Optional[str] = None) -> Optional[BackgroundJob]:
        """Return a job back to pending status (e.g., after GPU preemption)."""
        with self._lock:
            conn = self._get_conn()
            with conn:
                conn.execute(
                    """
                    UPDATE background_jobs
                    SET status = ?, started_at = NULL, error_message = ?
                    WHERE id = ?;
                    """,
                    (JobStatus.PENDING.value, reason, job_id),
                )
            return self.get_job(job_id)

    def cancel_job(self, job_id: str) -> Optional[BackgroundJob]:
        """Cancel a pending or running job."""
        with self._lock:
            conn = self._get_conn()
            with conn:
                now = time.time()
                conn.execute(
                    """
                    UPDATE background_jobs
                    SET status = ?, finished_at = COALESCE(finished_at, ?)
                    WHERE id = ? AND status IN (?, ?, ?);
                    """,
                    (
                        JobStatus.CANCELLED.value,
                        now,
                        job_id,
                        JobStatus.PENDING.value,
                        JobStatus.RUNNING.value,
                        JobStatus.PAUSED_GPU.value,
                    ),
                )
            return self.get_job(job_id)

    def append_log(self, job_id: str, text: str) -> Optional[BackgroundJob]:
        """Append incremental log output to a job."""
        with self._lock:
            conn = self._get_conn()
            with conn:
                conn.execute(
                    "UPDATE background_jobs SET output_log = output_log || ? WHERE id = ?;",
                    (text, job_id),
                )
            return self.get_job(job_id)

    def get_job(self, job_id: str) -> Optional[BackgroundJob]:
        """Fetch a single job by ID."""
        with self._lock:
            row = self._get_conn().execute(
                "SELECT * FROM background_jobs WHERE id = ?;", (job_id,)
            ).fetchone()
            return self._row_to_job(row) if row else None

    def list_jobs(
        self,
        status: Optional[Union[JobStatus, str]] = None,
        limit: int = 50,
    ) -> List[BackgroundJob]:
        """List queued/historical jobs ordered newest or highest priority first."""
        with self._lock:
            conn = self._get_conn()
            if status is not None:
                st = JobStatus(status).value
                rows = conn.execute(
                    """
                    SELECT * FROM background_jobs
                    WHERE status = ?
                    ORDER BY created_at DESC
                    LIMIT ?;
                    """,
                    (st, int(limit)),
                ).fetchall()
            else:
                rows = conn.execute(
                    """
                    SELECT * FROM background_jobs
                    ORDER BY created_at DESC
                    LIMIT ?;
                    """,
                    (int(limit),),
                ).fetchall()
            return [self._row_to_job(r) for r in rows]

    def get_stats(self) -> Dict[str, Any]:
        """Return aggregate job counts by status and total estimated cloud tokens saved."""
        with self._lock:
            conn = self._get_conn()
            counts = {s.value: 0 for s in JobStatus}
            for row in conn.execute(
                "SELECT status, COUNT(*) AS cnt FROM background_jobs GROUP BY status;"
            ).fetchall():
                counts[row["status"]] = int(row["cnt"])

            saved_row = conn.execute(
                "SELECT COALESCE(SUM(tokens_saved_estimate), 0) AS total_saved FROM background_jobs WHERE status = ?;",
                (JobStatus.COMPLETED.value,),
            ).fetchone()
            llm_pending_row = conn.execute(
                "SELECT COUNT(*) AS cnt FROM background_jobs WHERE status = ? AND kind != ?;",
                (JobStatus.PENDING.value, JobKind.DETERMINISTIC_CMD.value),
            ).fetchone()

            return {
                "counts": counts,
                "total_jobs": sum(counts.values()),
                "pending_llm_jobs": int(llm_pending_row["cnt"]) if llm_pending_row else 0,
                "tokens_saved_estimate": int(saved_row["total_saved"]) if saved_row else 0,
            }

    def close(self) -> None:
        """Close the SQLite connection."""
        with self._lock:
            if self._conn is not None:
                try:
                    self._conn.close()
                except Exception:
                    pass
                self._conn = None
