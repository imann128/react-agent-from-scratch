"""Long-term memory: facts persisted across separate `run_agent` calls,
retrieved back in by content rather than recency.

This is a different problem from `store.py`'s RunStore, worth keeping
separate rather than folding into one "storage" module: RunStore
persists *control-flow state* for one in-progress run (short-lived,
overwritten wholesale on every save, gone once the run is "done").
This module persists *facts* that should outlive any single run
indefinitely and grow into a small corpus queried by what's actually
in them.

Design choices, and the ones deliberately not made:

1. Storage granularity is a single opaque `fact` string per entry, not
   a (query, answer) pair. A `remember(fact)` tool call from inside a
   ReAct loop only ever has one string worth writing down -- "the user
   prefers metric units," "the user's staging DB is on port 5433" --
   and a two-field shape would just mean the model has to awkwardly
   split one thought into a `query` and an `answer` for storage.

2. Retrieval defaults to lexical similarity (term-frequency cosine
   over lowercased word tokens), computed in pure Python against
   `math`/`collections.Counter` -- no embeddings API, no vector DB, no
   new dependency. `embed_fn` is dependency-injected exactly the way
   `llm_call` is injected into the agent loop (see agent.py): pass a
   real embeddings call in production, pass a small deterministic fake
   in tests, and the default (`embed_fn=None`) needs neither and still
   works, network-free, at the scale this project actually operates
   at -- a few hundred remembered facts. If that stops being true,
   `recall`'s signature doesn't change; only what gets passed as
   `embed_fn` does.

3. Storage is SQLite, consistent with `store.py`'s reasoning: zero new
   infrastructure, and facts genuinely are relational, append-mostly
   rows, not ephemeral cache entries.

4. Every row carries a `namespace` (default `"default"`), and `recall()`
   only ever reads rows in the same namespace it's called with. Added
   after this module originally shipped with one shared, unpartitioned
   table -- every caller of `web/app.py` could read every other
   caller's remembered facts, since nothing distinguished them. This is
   real partitioning (an actual `WHERE namespace = ?`, not just a
   filter applied after the fact), but it is only as trustworthy as
   whoever supplies `namespace` -- this module has no way to verify a
   caller's identity, so a caller that can freely pick its own
   namespace string can still pick someone else's. `tools.py` sources
   `namespace` from a contextvar `web/app.py` sets per-request from an
   `X-Memory-Namespace` header; that header is caller-supplied, not
   cryptographically bound to anything, so genuine multi-tenant
   isolation still requires the *deployment* to put a trusted
   authentication layer in front of this API and have that layer set
   the header to a real, unspoofable identity -- not something this
   module (or `web/app.py` alone) can enforce on its own. Documented
   here rather than implied to be more than it is.
"""
from __future__ import annotations

import math
import re
import sqlite3
import time
from collections import Counter
from typing import Callable, List, Optional

from pydantic import BaseModel, Field, ValidationError

_WORD_RE = re.compile(r"[a-z0-9]+")


def _tokenize(text: str) -> List[str]:
    return _WORD_RE.findall(text.lower())


class RememberInput(BaseModel):
    fact: str = Field(
        min_length=1,
        max_length=2_000,
        description="A fact, preference, or note to store for later recall.",
    )


class RecallInput(BaseModel):
    query: str = Field(
        min_length=1,
        max_length=500,
        description="What to search previously remembered facts for.",
    )


DEFAULT_NAMESPACE = "default"


def _connect(store_path: str) -> sqlite3.Connection:
    conn = sqlite3.connect(store_path)
    conn.execute(
        "CREATE TABLE IF NOT EXISTS memories ("
        "id INTEGER PRIMARY KEY AUTOINCREMENT, "
        "text TEXT NOT NULL, "
        "created_at REAL NOT NULL, "
        "namespace TEXT NOT NULL DEFAULT 'default')"
    )
    # Migration for a memories.db written before `namespace` existed:
    # CREATE TABLE IF NOT EXISTS only applies the new column shape to a
    # freshly created table, so an existing on-disk file needs its own
    # ALTER TABLE. Every pre-existing row implicitly becomes part of
    # DEFAULT_NAMESPACE (SQLite backfills the column's DEFAULT for
    # existing rows), which is exactly the caller-facing behavior a
    # deployment upgrading in place should see: nothing already stored
    # becomes unreadable, it just now lives in the "default" bucket
    # rather than nowhere.
    existing_columns = {row[1] for row in conn.execute("PRAGMA table_info(memories)")}
    if "namespace" not in existing_columns:
        conn.execute(
            "ALTER TABLE memories ADD COLUMN namespace TEXT NOT NULL DEFAULT 'default'"
        )
    conn.commit()
    return conn


def remember(store_path: str, fact: str, namespace: str = DEFAULT_NAMESPACE) -> None:
    """Persist `fact` for later `recall()`, scoped to `namespace`.

    Validated through RememberInput first (non-empty, bounded length) --
    a ValueError here flows through the same "tool exceptions become
    Observations, not crashes" path as any other tool (see tools.py's
    module docstring).

    `namespace` partitions storage: `recall()` only ever returns facts
    remembered under the same namespace. See this module's docstring
    for what this does and doesn't guarantee -- it prevents *accidental*
    cross-tenant reads when every caller is honest about which
    namespace it is, but a caller that can freely choose its own
    namespace string can still choose someone else's. Real isolation
    needs the namespace to come from something the caller can't pick
    (authenticated identity), not from this function's input alone.
    """
    try:
        validated = RememberInput(fact=fact)
    except ValidationError as exc:
        raise ValueError(f"Invalid remember input: {exc}") from exc
    conn = _connect(store_path)
    try:
        conn.execute(
            "INSERT INTO memories (text, created_at, namespace) VALUES (?, ?, ?)",
            (validated.fact, time.time(), namespace),
        )
        conn.commit()
    finally:
        conn.close()


def _cosine_tokens(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    common = set(a) & set(b)
    dot = sum(a[t] * b[t] for t in common)
    norm_a = math.sqrt(sum(v * v for v in a.values()))
    norm_b = math.sqrt(sum(v * v for v in b.values()))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _cosine_vectors(a: List[float], b: List[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(y * y for y in b))
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def recall(
    store_path: str,
    query: str,
    k: int = 3,
    embed_fn: Optional[Callable[[str], List[float]]] = None,
    namespace: str = DEFAULT_NAMESPACE,
) -> List[str]:
    """Return up to `k` stored facts most relevant to `query`, most
    relevant first, considering only facts remembered under the same
    `namespace` (see `remember()`'s docstring for what that isolation
    does and doesn't guarantee). Facts scoring exactly 0 similarity (no
    lexical overlap under the default scorer, or zero cosine similarity
    under `embed_fn`) are excluded rather than padding the result with
    noise the model would have to reason its way past.

    `embed_fn`: optional `text -> vector` callable. When given,
    similarity is cosine distance between `embed_fn(query)` and
    `embed_fn(fact)` for each stored fact -- real embeddings, if you
    want them. When None (the default), similarity is term-frequency
    cosine over lowercased word tokens -- see this module's docstring
    for why that's the default rather than an afterthought.
    """
    try:
        validated_query = RecallInput(query=query).query
    except ValidationError as exc:
        raise ValueError(f"Invalid recall input: {exc}") from exc

    conn = _connect(store_path)
    try:
        rows = conn.execute(
            "SELECT text FROM memories WHERE namespace = ? ORDER BY created_at ASC",
            (namespace,),
        ).fetchall()
    finally:
        conn.close()
    if not rows:
        return []

    texts = [r[0] for r in rows]

    if embed_fn is not None:
        query_vec = embed_fn(validated_query)
        scored = [(_cosine_vectors(query_vec, embed_fn(t)), t) for t in texts]
    else:
        query_tf = Counter(_tokenize(validated_query))
        scored = [(_cosine_tokens(query_tf, Counter(_tokenize(t))), t) for t in texts]

    relevant = [(score, t) for score, t in scored if score > 0]
    relevant.sort(key=lambda pair: pair[0], reverse=True)
    return [t for _, t in relevant[:k]]
