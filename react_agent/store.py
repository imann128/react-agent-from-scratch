"""SQLite-backed persistence for AgentState (see state.py).

`state.py`'s docstring described the missing half of the picture:
"a web layer's job becomes: load state, call advance, save state,
return the event to the frontend." RunStore is the load/save half of
that sentence -- the piece that actually lets `AgentState.to_dict()` /
`from_dict()` cross a process boundary instead of just proving in a
test that it *could*.

Why SQLite over Redis here specifically: run state (created ->
running -> awaiting_approval -> done) is relational data with a real
lifecycle, not a cache entry -- it doesn't need a TTL, doesn't need
sub-millisecond access, and there's exactly one reader/writer pattern
(load, mutate, save). SQLite gets that for free, as a stdlib import,
with zero new infrastructure to run or configure -- consistent with
this project's `requirements.txt` currently having exactly one
external dependency. WAL mode is enabled so multiple worker processes
on the same host can read/write the same file concurrently without
corrupting it, which covers the scaling story this project actually
has (a handful of app-server processes behind a load balancer on one
or a few hosts). If this genuinely needs multi-machine horizontal
scaling with heavy concurrent writes someday, the thing to reach for
is Postgres, not Redis -- run state's lifecycle doesn't change, only
the connection string does; nothing above this class would need to.
"""
from __future__ import annotations

import json
import sqlite3
import threading
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

from .state import AgentState


class RunStore:
    """Persists AgentState across requests/processes, keyed by run_id.

    Typical web-layer usage:

        store = RunStore("agent_runs.db")
        state = store.load(run_id) or start_agent(query, ...)
        state, events = advance(state, llm_call, approval=approval)
        store.save(run_id, state)
        return events  # to the frontend

    Any process pointed at the same `db_path` can do this -- there is
    no in-memory object any single worker needs to keep alive between
    calls, which is the entire point (see state.py's module docstring
    for what this replaces and why).

    Thread-safety note: a web framework that defines handlers as plain
    `def` (not `async def`) -- FastAPI included -- runs each request in
    a worker thread from a pool, not necessarily the thread that
    constructed this RunStore. `sqlite3` connections refuse cross-thread
    use by default (`check_same_thread=True`), which surfaces as
    "SQLite objects created in a thread can only be used in that same
    thread" the first time two requests land on different threads --
    exactly what happened wiring this into web/app.py. Fixed here with
    `check_same_thread=False` plus an explicit `threading.Lock` around
    every use of the connection: disabling the check alone isn't
    sufficient, since concurrent threads issuing statements on one
    shared connection can still interleave and corrupt in-flight state;
    the lock is what actually serializes access.
    """

    def __init__(self, db_path: str = "agent_runs.db"):
        self.db_path = db_path
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False)
        if db_path != ":memory:":
            # WAL mode is what makes concurrent access from multiple
            # *processes* on one host safe; ":memory:" databases are
            # private to a single connection regardless, so it's
            # skipped there (and would error on some SQLite builds).
            self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS runs ("
            "run_id TEXT PRIMARY KEY, "
            "state_json TEXT NOT NULL, "
            "status TEXT NOT NULL, "
            "updated_at REAL NOT NULL)"
        )
        self._conn.commit()

    def save(self, run_id: str, state: AgentState) -> None:
        """Upsert `state` under `run_id`, overwriting whatever was
        stored there before. The web layer's job is "load, advance,
        save" -- a full replace each time, never an append.
        """
        with self._lock:
            self._conn.execute(
                "INSERT INTO runs (run_id, state_json, status, updated_at) "
                "VALUES (?, ?, ?, ?) "
                "ON CONFLICT(run_id) DO UPDATE SET "
                "state_json = excluded.state_json, "
                "status = excluded.status, "
                "updated_at = excluded.updated_at",
                (run_id, json.dumps(state.to_dict()), state.status, time.time()),
            )
            self._conn.commit()

    def load(self, run_id: str) -> Optional[AgentState]:
        """Returns the AgentState stored under `run_id`, or None if no
        run with that id has been saved. The returned object is
        rebuilt from JSON -- never the same Python object `save()` was
        given, and not necessarily produced by the same process.
        """
        with self._lock:
            row = self._conn.execute(
                "SELECT state_json FROM runs WHERE run_id = ?", (run_id,)
            ).fetchone()
        if row is None:
            return None
        return AgentState.from_dict(json.loads(row[0]))

    def delete(self, run_id: str) -> None:
        with self._lock:
            self._conn.execute("DELETE FROM runs WHERE run_id = ?", (run_id,))
            self._conn.commit()

    def list_pending(self) -> List[str]:
        """run_ids currently status="awaiting_approval" -- e.g. to back
        a dashboard of approvals a human still needs to act on.
        Oldest-pending-first, since that's the natural order for a
        queue of things a human still owes a decision on.
        """
        with self._lock:
            rows = self._conn.execute(
                "SELECT run_id FROM runs WHERE status = 'awaiting_approval' "
                "ORDER BY updated_at ASC"
            ).fetchall()
        return [r[0] for r in rows]

    def list_all(self, status: Optional[str] = None) -> List[Tuple[str, str]]:
        """(run_id, status) pairs for every stored run, most-recently-
        updated first -- e.g. to back a "Traces" table of every session,
        not just ones awaiting approval. Pass `status` to filter to one
        state ("running" | "awaiting_approval" | "done").
        """
        with self._lock:
            if status is not None:
                rows = self._conn.execute(
                    "SELECT run_id, status FROM runs WHERE status = ? "
                    "ORDER BY updated_at DESC",
                    (status,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT run_id, status FROM runs ORDER BY updated_at DESC"
                ).fetchall()
        return [(r[0], r[1]) for r in rows]

    def list_summaries(self, status: Optional[str] = None) -> List[Dict[str, Any]]:
        """Like `list_all`, but each entry also carries `step`,
        `max_steps`, and `result` -- pulled out of the stored
        `state_json` rather than a denormalized column, since this is
        for a UI table (e.g. a Traces view) that wants more than bare
        status without paying for a `load()` (and a full message
        transcript) per row.
        """
        with self._lock:
            if status is not None:
                rows = self._conn.execute(
                    "SELECT run_id, state_json FROM runs WHERE status = ? "
                    "ORDER BY updated_at DESC",
                    (status,),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT run_id, state_json FROM runs ORDER BY updated_at DESC"
                ).fetchall()
        summaries = []
        for run_id, state_json in rows:
            data = json.loads(state_json)
            summaries.append({
                "run_id": run_id,
                "status": data.get("status"),
                "step": data.get("step"),
                "max_steps": data.get("max_steps"),
                "result": data.get("result"),
            })
        return summaries

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> "RunStore":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()


def new_run_id() -> str:
    """Convenience id generator for callers with no id of their own
    (e.g. a request/session id from a web framework) to key runs by.
    RunStore itself never generates ids -- the caller is what actually
    needs to correlate a run_id with a user's session or request, so
    it owns that decision.
    """
    return uuid.uuid4().hex
