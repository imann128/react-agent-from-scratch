import sqlite3

import pytest

from react_agent.memory import DEFAULT_NAMESPACE, RecallInput, RememberInput, recall, remember


class TestRememberAndRecall:
    def test_recall_returns_empty_list_when_nothing_stored(self, tmp_path):
        db = str(tmp_path / "mem.db")
        assert recall(db, "anything") == []

    def test_remember_then_recall_finds_the_fact(self, tmp_path):
        db = str(tmp_path / "mem.db")
        remember(db, "the user prefers metric units")
        results = recall(db, "what units does the user like")
        assert results == ["the user prefers metric units"]

    def test_recall_ranks_more_relevant_facts_first(self, tmp_path):
        db = str(tmp_path / "mem.db")
        remember(db, "the user's favorite color is blue")
        remember(db, "the staging database runs on port 5433")
        remember(db, "the user prefers dark mode and blue accent colors")

        results = recall(db, "what color does the user like", k=3)
        # Both color-related facts should outrank the unrelated DB port
        # fact. This is plain lexical (token-exact) overlap, not a
        # thesaurus, so "color" scores against "color" but not against
        # "colors" -- the fact sharing the literal token "color" with
        # the query ranks above the one that only shares "user".
        assert results[0] == "the user's favorite color is blue"
        assert "the staging database runs on port 5433" not in results[:2]

    def test_recall_excludes_facts_with_zero_overlap(self, tmp_path):
        db = str(tmp_path / "mem.db")
        remember(db, "completely unrelated fact about tectonic plates")
        results = recall(db, "favorite pizza topping")
        assert results == []

    def test_recall_respects_k_limit(self, tmp_path):
        db = str(tmp_path / "mem.db")
        for i in range(5):
            remember(db, f"fact number {i} about apples and oranges")
        results = recall(db, "apples and oranges", k=2)
        assert len(results) == 2

    def test_recall_with_injected_embed_fn_uses_vector_similarity(self, tmp_path):
        # A deterministic fake embed_fn, the same dependency-injection
        # pattern make_fake_llm uses for llm_call: no real embeddings
        # API, no network, fully reproducible.
        vectors = {
            "the user lives in Lahore": [1.0, 0.0],
            "the user's cat is named Whiskers": [0.0, 1.0],
            "where does the user live": [1.0, 0.0],
        }

        def embed_fn(text):
            return vectors[text]

        db = str(tmp_path / "mem.db")
        remember(db, "the user lives in Lahore")
        remember(db, "the user's cat is named Whiskers")

        results = recall(db, "where does the user live", embed_fn=embed_fn)
        assert results == ["the user lives in Lahore"]

    def test_remember_rejects_empty_fact(self, tmp_path):
        db = str(tmp_path / "mem.db")
        with pytest.raises(ValueError):
            remember(db, "")

    def test_remember_rejects_oversized_fact(self, tmp_path):
        db = str(tmp_path / "mem.db")
        with pytest.raises(ValueError):
            remember(db, "x" * 5000)

    def test_recall_rejects_empty_query(self, tmp_path):
        db = str(tmp_path / "mem.db")
        with pytest.raises(ValueError):
            recall(db, "")

    def test_memories_persist_across_separate_calls_same_file(self, tmp_path):
        # No connection or object is shared between these two calls --
        # each remember()/recall() opens and closes its own sqlite3
        # connection, proving the fact is actually durable on disk
        # rather than living in some retained in-memory handle.
        db = str(tmp_path / "mem.db")
        remember(db, "first session fact about deployments")
        remember(db, "second session fact about deployments")
        results = recall(db, "deployments")
        assert len(results) == 2


class TestNamespaceIsolation:
    def test_recall_only_sees_facts_from_the_same_namespace(self, tmp_path):
        db = str(tmp_path / "mem.db")
        remember(db, "alice's favorite color is blue", namespace="alice")
        remember(db, "bob's favorite color is red", namespace="bob")

        alice_results = recall(db, "favorite color", namespace="alice")
        bob_results = recall(db, "favorite color", namespace="bob")

        assert alice_results == ["alice's favorite color is blue"]
        assert bob_results == ["bob's favorite color is red"]

    def test_unspecified_namespace_defaults_to_default_and_is_shared(self, tmp_path):
        # Backward-compatible: a caller that never mentions namespace
        # sees the exact same "one shared bucket" behavior this module
        # had before namespacing was added.
        db = str(tmp_path / "mem.db")
        remember(db, "shared fact")
        assert recall(db, "shared fact") == ["shared fact"]
        assert recall(db, "shared fact", namespace=DEFAULT_NAMESPACE) == ["shared fact"]

    def test_existing_db_without_namespace_column_is_migrated_in_place(self, tmp_path):
        # Simulates a memories.db written before namespace existed:
        # hand-create the pre-migration schema and a row, then confirm
        # _connect()'s ALTER TABLE picks it up and the row becomes
        # readable under DEFAULT_NAMESPACE rather than vanishing or
        # raising.
        db = str(tmp_path / "legacy_mem.db")
        conn = sqlite3.connect(db)
        conn.execute(
            "CREATE TABLE memories (id INTEGER PRIMARY KEY AUTOINCREMENT, "
            "text TEXT NOT NULL, created_at REAL NOT NULL)"
        )
        conn.execute(
            "INSERT INTO memories (text, created_at) VALUES (?, ?)",
            ("a fact from before namespaces existed", 0.0),
        )
        conn.commit()
        conn.close()

        results = recall(db, "fact from before namespaces")
        assert results == ["a fact from before namespaces existed"]

    def test_namespace_containing_facts_does_not_leak_into_a_different_query_namespace(
        self, tmp_path
    ):
        db = str(tmp_path / "mem.db")
        remember(db, "only visible in namespace one", namespace="one")
        assert recall(db, "only visible", namespace="two") == []


class TestSchemas:
    def test_remember_input_validates_fact_field(self):
        assert RememberInput(fact="ok").fact == "ok"
        with pytest.raises(Exception):
            RememberInput(fact="")

    def test_recall_input_validates_query_field(self):
        assert RecallInput(query="ok").query == "ok"
        with pytest.raises(Exception):
            RecallInput(query="")
