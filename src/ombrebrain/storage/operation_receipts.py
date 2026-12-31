"""Durable M1 operation receipt and revocation store for Ombre-Brain.

Stored inside ``<buckets_dir>/_cognition/operation_receipts.sqlite3`` with WAL
and immediate transactions so create/merge timeout retries return the exact
persisted receipt instead of duplicating buckets, and revocations persist
across restarts.
"""

from __future__ import annotations

from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import threading
from typing import Any


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


class OmOperationReceiptStore:
    """Thread-safe SQLite store for OM M1 operation receipts and revocations."""

    def __init__(self, buckets_dir: Path | str) -> None:
        self.db_path = Path(buckets_dir) / "_cognition" / "operation_receipts.sqlite3"
        self._lock = threading.RLock()
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(
            str(self.db_path),
            timeout=5.0,
            isolation_level=None,
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=FULL")
        conn.execute("PRAGMA busy_timeout=5000")
        return conn

    def _init_schema(self) -> None:
        with self._lock, closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS om_operation_receipts (
                        operation_id TEXT PRIMARY KEY,
                        domain_key TEXT NOT NULL DEFAULT '',
                        op_type TEXT NOT NULL,
                        bucket_id TEXT NOT NULL,
                        action TEXT NOT NULL,
                        revision INTEGER NOT NULL DEFAULT 1,
                        source_refs_json TEXT NOT NULL DEFAULT '[]',
                        origin TEXT NOT NULL DEFAULT '',
                        non_reality INTEGER NOT NULL DEFAULT 0,
                        content_digest TEXT NOT NULL DEFAULT '',
                        status TEXT NOT NULL DEFAULT 'confirmed',
                        recorded_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    """
                    CREATE TABLE IF NOT EXISTS om_revocations (
                        revocation_id TEXT PRIMARY KEY,
                        domain_key TEXT NOT NULL DEFAULT '',
                        target_type TEXT NOT NULL,
                        target_id TEXT NOT NULL,
                        revoked_version INTEGER NOT NULL DEFAULT 1,
                        scope TEXT NOT NULL DEFAULT 'retract_memory_and_use',
                        active INTEGER NOT NULL DEFAULT 1,
                        recorded_at TEXT NOT NULL
                    )
                    """
                )
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_om_revocations_target "
                    "ON om_revocations (target_id, active)"
                )
                conn.commit()
            except Exception:
                conn.rollback()
                raise

    def get_receipt(self, operation_id: str) -> dict[str, Any] | None:
        clean_id = str(operation_id or "").strip()
        if not clean_id:
            return None
        with self._lock, closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT * FROM om_operation_receipts WHERE operation_id=?",
                (clean_id,),
            ).fetchone()
            if row is None:
                return None
            return {
                "operation_id": str(row["operation_id"]),
                "domain_key": str(row["domain_key"]),
                "op_type": str(row["op_type"]),
                "bucket_id": str(row["bucket_id"]),
                "action": str(row["action"]),
                "revision": int(row["revision"]),
                "source_refs": json.loads(row["source_refs_json"] or "[]"),
                "origin": str(row["origin"]),
                "non_reality": bool(row["non_reality"]),
                "content_digest": str(row["content_digest"] or ""),
                "status": str(row["status"]),
                "reliable": True,
                "recorded_at": str(row["recorded_at"]),
            }

    def put_receipt(
        self,
        *,
        operation_id: str,
        domain_key: str = "",
        op_type: str = "hold_memory",
        bucket_id: str,
        action: str,
        revision: int = 1,
        source_refs: list[str] | tuple[str, ...] = (),
        origin: str = "",
        non_reality: bool = False,
        content_digest: str = "",
        status: str = "confirmed",
    ) -> dict[str, Any]:
        clean_id = str(operation_id or "").strip()
        if not clean_id:
            raise ValueError("empty_operation_id")
        now = _utc_now()
        refs = [str(x).strip() for x in (source_refs or ()) if str(x).strip()]
        clean_dom = str(domain_key or "")
        clean_digest = str(content_digest or "")
        with self._lock, closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                existing = conn.execute(
                    "SELECT * FROM om_operation_receipts WHERE operation_id=?",
                    (clean_id,),
                ).fetchone()
                if existing is not None:
                    ex_dom = str(existing["domain_key"] or "")
                    ex_digest = str(existing["content_digest"] or "")
                    if (ex_dom and clean_dom and ex_dom != clean_dom) or (
                        ex_digest and clean_digest and ex_digest != clean_digest
                    ):
                        conn.rollback()
                        raise ValueError("IDENTITY_CONFLICT")
                    conn.commit()
                    return {
                        "operation_id": str(existing["operation_id"]),
                        "domain_key": ex_dom,
                        "op_type": str(existing["op_type"]),
                        "bucket_id": str(existing["bucket_id"]),
                        "action": str(existing["action"]),
                        "revision": int(existing["revision"]),
                        "source_refs": json.loads(existing["source_refs_json"] or "[]"),
                        "origin": str(existing["origin"]),
                        "non_reality": bool(existing["non_reality"]),
                        "content_digest": ex_digest,
                        "status": str(existing["status"]),
                        "reliable": True,
                        "recorded_at": str(existing["recorded_at"]),
                    }
                conn.execute(
                    """
                    INSERT INTO om_operation_receipts (
                        operation_id, domain_key, op_type, bucket_id, action, revision,
                        source_refs_json, origin, non_reality, content_digest, status, recorded_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        clean_id,
                        clean_dom,
                        str(op_type or "hold_memory"),
                        str(bucket_id),
                        str(action),
                        int(revision),
                        json.dumps(refs, ensure_ascii=False),
                        str(origin or ""),
                        1 if non_reality else 0,
                        clean_digest,
                        str(status or "confirmed"),
                        now,
                    ),
                )
                conn.commit()
                return {
                    "operation_id": clean_id,
                    "domain_key": clean_dom,
                    "op_type": str(op_type or "hold_memory"),
                    "bucket_id": str(bucket_id),
                    "action": str(action),
                    "revision": int(revision),
                    "source_refs": refs,
                    "origin": str(origin or ""),
                    "non_reality": bool(non_reality),
                    "content_digest": clean_digest,
                    "status": str(status or "confirmed"),
                    "reliable": True,
                    "recorded_at": now,
                }
            except Exception:
                conn.rollback()
                raise

    def record_revocation(
        self,
        *,
        revocation_id: str,
        target_id: str,
        target_type: str = "original",
        domain_key: str = "",
        revoked_version: int = 1,
        scope: str = "retract_memory_and_use",
    ) -> dict[str, Any]:
        now = _utc_now()
        with self._lock, closing(self._connect()) as conn:
            conn.execute("BEGIN IMMEDIATE")
            try:
                conn.execute(
                    """
                    INSERT INTO om_revocations (
                        revocation_id, domain_key, target_type, target_id,
                        revoked_version, scope, active, recorded_at
                    ) VALUES (?, ?, ?, ?, ?, ?, 1, ?)
                    ON CONFLICT(revocation_id) DO UPDATE SET
                        active=1, revoked_version=MAX(om_revocations.revoked_version, excluded.revoked_version),
                        recorded_at=excluded.recorded_at
                    """,
                    (
                        str(revocation_id),
                        str(domain_key or ""),
                        str(target_type or "original"),
                        str(target_id),
                        int(revoked_version),
                        str(scope or "retract_memory_and_use"),
                        now,
                    ),
                )
                conn.commit()
                return {
                    "revocation_id": str(revocation_id),
                    "domain_key": str(domain_key or ""),
                    "target_type": str(target_type or "original"),
                    "target_id": str(target_id),
                    "revoked_version": int(revoked_version),
                    "scope": str(scope or "retract_memory_and_use"),
                    "active": True,
                    "recorded_at": now,
                }
            except Exception:
                conn.rollback()
                raise

    def active_revoked_entries(self) -> list[tuple[str, str, str]]:
        """Return all active (domain_key, target_id, scope) revocation tuples."""
        with self._lock, closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT domain_key, target_id, scope FROM om_revocations WHERE active=1"
            ).fetchall()
        return [
            (
                str(row["domain_key"] or ""),
                str(row["target_id"] or ""),
                str(row["scope"] or "retract_memory_and_use"),
            )
            for row in rows
            if str(row["target_id"] or "").strip()
        ]

    def active_revoked_targets(
        self,
        *,
        domain_key: str | None = None,
        purpose: str | None = None,
    ) -> set[str]:
        """Return revoked target_ids strictly scoped to ``domain_key`` (never cross-domain)."""
        clean_dom = str(domain_key or "").strip()
        result: set[str] = set()
        for row_dom, target_id, scope in self.active_revoked_entries():
            if clean_dom:
                if row_dom != clean_dom:
                    continue
            else:
                if row_dom:
                    continue
            if scope == "retract_memory_and_use":
                result.add(target_id)
            elif scope in ("forbid_proactive_mention", "cancel_reminder", "pause_until_day_end"):
                if purpose == "proactive_contact":
                    result.add(target_id)
        return result

    def is_any_revoked(
        self,
        target_ids: list[str] | tuple[str, ...],
        *,
        domain_key: str | None = None,
        purpose: str | None = None,
    ) -> bool:
        clean = {str(t).strip() for t in (target_ids or ()) if str(t).strip()}
        if not clean:
            return False
        return bool(clean & self.active_revoked_targets(domain_key=domain_key, purpose=purpose))


_STORES: dict[str, OmOperationReceiptStore] = {}
_STORES_LOCK = threading.RLock()


def get_om_receipt_store(buckets_dir: Path | str) -> OmOperationReceiptStore:
    key = str(Path(buckets_dir).resolve())
    with _STORES_LOCK:
        store = _STORES.get(key)
        if store is None:
            store = OmOperationReceiptStore(buckets_dir)
            _STORES[key] = store
        return store


def peek_om_revoked_entries(buckets_dir: Path | str) -> list[tuple[str, str, str]]:
    """Read-only lookup of active revocation tuples; NEVER creates directories or SQLite files."""
    db_path = (Path(buckets_dir) / "_cognition" / "operation_receipts.sqlite3").resolve()
    if not db_path.exists():
        return []
    return get_om_receipt_store(buckets_dir).active_revoked_entries()


def peek_om_revoked_targets(
    buckets_dir: Path | str,
    *,
    domain_key: str | None = None,
    purpose: str | None = None,
) -> set[str]:
    """Read-only lookup of active revocations; NEVER creates directories or SQLite files."""
    db_path = (Path(buckets_dir) / "_cognition" / "operation_receipts.sqlite3").resolve()
    if not db_path.exists():
        return set()
    return get_om_receipt_store(buckets_dir).active_revoked_targets(
        domain_key=domain_key,
        purpose=purpose,
    )
