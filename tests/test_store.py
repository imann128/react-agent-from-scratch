from react_agent.state import advance, start_agent
from react_agent.store import RunStore, new_run_id


def make_fake_llm(responses):
    responses = iter(responses)

    def call(messages):
        return next(responses)

    return call


class TestRunStoreBasics:
    def test_load_missing_run_returns_none(self, tmp_path):
        store = RunStore(str(tmp_path / "runs.db"))
        assert store.load("nonexistent") is None
        store.close()

    def test_save_then_load_round_trips_state(self, tmp_path):
        store = RunStore(str(tmp_path / "runs.db"))
        state = start_agent("what is 6 * 7?", sensitive_tools=["calculator"])
        store.save("run-1", state)

        loaded = store.load("run-1")
        assert loaded.messages == state.messages
        assert loaded.status == state.status
        assert loaded.sensitive_tools == state.sensitive_tools
        store.close()

    def test_save_overwrites_previous_state_for_same_run_id(self, tmp_path):
        store = RunStore(str(tmp_path / "runs.db"))
        state = start_agent("q")
        store.save("run-1", state)

        llm = make_fake_llm(["Thought: done.\nFinal Answer: 42"])
        state, _ = advance(state, llm)
        store.save("run-1", state)

        loaded = store.load("run-1")
        assert loaded.status == "done"
        assert loaded.result == "42"
        store.close()

    def test_delete_removes_the_run(self, tmp_path):
        store = RunStore(str(tmp_path / "runs.db"))
        store.save("run-1", start_agent("q"))
        store.delete("run-1")
        assert store.load("run-1") is None
        store.close()

    def test_list_pending_returns_only_awaiting_approval_runs(self, tmp_path):
        store = RunStore(str(tmp_path / "runs.db"))

        llm = make_fake_llm(["Thought: compute it.\nAction: calculator\nAction Input: 6 * 7"])
        pending_state = start_agent("q1", sensitive_tools=["calculator"])
        pending_state, _ = advance(pending_state, llm)
        store.save("pending-run", pending_state)

        done_state, _ = advance(start_agent("q2"), make_fake_llm(["Thought: done.\nFinal Answer: 1"]))
        store.save("done-run", done_state)

        store.save("fresh-run", start_agent("q3"))

        assert store.list_pending() == ["pending-run"]
        store.close()

    def test_list_all_returns_every_run_optionally_filtered(self, tmp_path):
        store = RunStore(str(tmp_path / "runs.db"))
        store.save("run-a", start_agent("q1"))
        done_state, _ = advance(
            start_agent("q2"), make_fake_llm(["Thought: done.\nFinal Answer: 1"])
        )
        store.save("run-b", done_state)

        all_runs = dict(store.list_all())
        assert all_runs == {"run-a": "running", "run-b": "done"}

        done_only = dict(store.list_all(status="done"))
        assert done_only == {"run-b": "done"}
        store.close()

    def test_list_summaries_includes_step_and_result(self, tmp_path):
        store = RunStore(str(tmp_path / "runs.db"))
        done_state, _ = advance(
            start_agent("q1", max_steps=5),
            make_fake_llm(["Thought: done.\nFinal Answer: 42"]),
        )
        store.save("run-done", done_state)
        store.save("run-fresh", start_agent("q2"))

        summaries = {s["run_id"]: s for s in store.list_summaries()}
        assert summaries["run-done"]["status"] == "done"
        assert summaries["run-done"]["step"] == 1
        assert summaries["run-done"]["max_steps"] == 5
        assert summaries["run-done"]["result"] == "42"
        assert summaries["run-fresh"]["result"] is None

        filtered = store.list_summaries(status="done")
        assert [s["run_id"] for s in filtered] == ["run-done"]
        store.close()

    def test_context_manager_closes_connection(self, tmp_path):
        db_path = str(tmp_path / "runs.db")
        with RunStore(db_path) as store:
            store.save("run-1", start_agent("q"))
        # A second RunStore over the same file must see what the first
        # one wrote and committed -- proves __exit__ actually closed
        # (and thus flushed) the connection rather than just going out
        # of scope.
        reopened = RunStore(db_path)
        assert reopened.load("run-1") is not None
        reopened.close()

    def test_new_run_id_generates_distinct_ids(self):
        ids = {new_run_id() for _ in range(20)}
        assert len(ids) == 20

    def test_save_and_load_work_from_a_different_thread(self, tmp_path):
        # Regression guard for the exact failure this store hit wiring
        # into web/app.py: FastAPI runs sync `def` handlers in a
        # worker-thread pool, so a RunStore constructed on the main
        # thread must still be usable from a different thread on the
        # very next call. Without check_same_thread=False this raises
        # "SQLite objects created in a thread can only be used in that
        # same thread" the moment two requests land on different
        # threads.
        import concurrent.futures

        store = RunStore(str(tmp_path / "runs.db"))
        state = start_agent("q")

        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
            pool.submit(store.save, "run-1", state).result()
            loaded = pool.submit(store.load, "run-1").result()

        assert loaded is not None
        assert loaded.messages == state.messages
        store.close()

    def test_concurrent_saves_from_multiple_threads_do_not_corrupt_state(self, tmp_path):
        # Not just "does it error" -- proves the lock actually
        # serializes access: 20 threads hammering save() on 20
        # different run_ids concurrently must all land correctly, with
        # no interleaved/corrupted row.
        import concurrent.futures

        store = RunStore(str(tmp_path / "runs.db"))
        states = {f"run-{i}": start_agent(f"query {i}") for i in range(20)}

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            list(pool.map(lambda item: store.save(*item), states.items()))

        for run_id, state in states.items():
            loaded = store.load(run_id)
            assert loaded.messages[1]["content"] == state.messages[1]["content"]
        store.close()


class TestCrossProcessHandoff:
    """The property a paused generator structurally cannot offer: a
    completely different RunStore object -- standing in for a
    different worker process -- can pick up a run and finish it,
    having received nothing but the run_id and a shared db file.
    """

    def test_full_hitl_flow_split_across_two_store_instances(self, tmp_path):
        db_path = str(tmp_path / "runs.db")
        script = [
            "Thought: compute it.\nAction: calculator\nAction Input: 6 * 7",
            "Thought: done.\nFinal Answer: 42",
        ]
        llm = make_fake_llm(script)

        # "Worker A" handles the request that starts the run and gets
        # as far as the approval gate.
        worker_a_store = RunStore(db_path)
        state = start_agent("q", sensitive_tools=["calculator"])
        state, events = advance(state, llm)
        assert events[-1]["type"] == "needs_approval"
        worker_a_store.save("shared-run", state)
        worker_a_store.close()
        del state  # nothing about worker A survives past this point

        # "Worker B" -- a distinct RunStore, simulating a different
        # process entirely -- loads the run fresh from disk and resumes
        # it with the human's decision.
        worker_b_store = RunStore(db_path)
        resumed_state = worker_b_store.load("shared-run")
        assert resumed_state.status == "awaiting_approval"

        resumed_state, events = advance(resumed_state, llm, approval=True)
        assert events[0]["content"] == "42"
        worker_b_store.save("shared-run", resumed_state)
        worker_b_store.close()

        # "Worker C" finishes it off.
        worker_c_store = RunStore(db_path)
        final_state = worker_c_store.load("shared-run")
        final_state, events = advance(final_state, llm)
        assert final_state.status == "done"
        assert final_state.result == "42"
        worker_c_store.close()
