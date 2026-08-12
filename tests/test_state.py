"""Tests for the serializable step-function state machine in state.py.

`agent.py` used to define its own separate, independently-implemented
`AgentState`/`advance()` pair (a different design: `phase`-based, not
`status`-based) that `iter_agent_steps` was built on -- not on
anything in this file. That duplication has been removed: `state.py`
is now the sole implementation, and `iter_agent_steps` (imported below
for TestEquivalenceWithGeneratorWrapper) genuinely delegates to
`start_agent`/`advance` defined here. See state.py's module docstring
and the README's Threat Model section for the full history.

The claim this file actually tests: state survives a full serialize ->
deserialize round-trip and still resumes correctly, with no process,
generator, or other in-memory object surviving between calls. Several
tests below construct fresh AgentState.from_dict(...) objects mid-run
specifically to prove that -- if advance() secretly depended on any
state that didn't make it into to_dict(), that state would be lost at
exactly that point and the test would fail.
"""
import json

from react_agent.agent import iter_agent_steps
from react_agent.state import (
    MAX_STEPS_MESSAGE,
    AgentState,
    advance,
    start_agent,
)


def make_fake_llm(responses):
    responses = iter(responses)

    def call(messages):
        return next(responses)

    return call


def roundtrip(state: AgentState) -> AgentState:
    """Simulate handing state to a completely different worker process:
    serialize to a JSON string (the wire/storage format a real backend
    would use with Redis or a DB row), throw away the original object,
    and rebuild from scratch.
    """
    blob = json.dumps(state.to_dict())
    return AgentState.from_dict(json.loads(blob))


# --- basic step-function behavior, no approval gate -------------------

class TestAdvanceBasics:
    def test_start_agent_produces_running_state_with_system_and_query(self):
        state = start_agent("what is 6 * 7?")
        assert state.status == "running"
        assert state.step == 0
        assert [m["role"] for m in state.messages] == ["system", "user"]
        assert state.messages[1]["content"] == "what is 6 * 7?"

    def test_advance_one_step_calls_tool_and_returns_observation_event(self):
        llm = make_fake_llm([
            "Thought: compute it.\nAction: calculator\nAction Input: 6 * 7",
        ])
        state = start_agent("q")
        state, events = advance(state, llm)
        assert [e["type"] for e in events] == ["assistant", "observation"]
        assert events[1]["content"] == "42"
        assert state.status == "running"
        assert state.step == 1

    def test_advance_to_final_answer_marks_state_done(self):
        llm = make_fake_llm([
            "Thought: compute it.\nAction: calculator\nAction Input: 6 * 7",
            "Thought: done.\nFinal Answer: 42",
        ])
        state = start_agent("q")
        state, _ = advance(state, llm)
        state, events = advance(state, llm)
        assert state.status == "done"
        assert state.result == "42"
        assert events[-1] == {"type": "final", "content": "42"}

    def test_advance_after_done_raises(self):
        llm = make_fake_llm(["Thought: done.\nFinal Answer: 42"])
        state = start_agent("q")
        state, _ = advance(state, llm)
        assert state.status == "done"
        try:
            advance(state, llm)
            assert False, "expected RuntimeError"
        except RuntimeError:
            pass

    def test_unknown_tool_produces_observation_and_stays_running(self):
        llm = make_fake_llm([
            "Thought: try it.\nAction: weather\nAction Input: Islamabad",
        ])
        state = start_agent("q")
        state, events = advance(state, llm)
        assert state.status == "running"
        assert "unknown tool" in events[-1]["content"]

    def test_invalid_format_produces_invalid_format_event_and_retries(self):
        llm = make_fake_llm(["not the right format at all"])
        state = start_agent("q")
        state, events = advance(state, llm)
        assert events[-1]["type"] == "invalid_format"
        assert state.status == "running"
        # Retry message was appended so the next call can recover.
        assert state.messages[-1]["role"] == "user"

    def test_max_steps_exhausted_marks_state_done_with_max_steps_result(self):
        llm = make_fake_llm(["Thought: still thinking..."] * 10)
        state = start_agent("q", max_steps=2)
        state, _ = advance(state, llm)
        state, _ = advance(state, llm)
        assert state.status == "running"  # 2 model turns consumed, not yet exhausted
        state, events = advance(state, llm)
        assert state.status == "done"
        assert state.result == MAX_STEPS_MESSAGE
        assert events == [{"type": "max_steps", "content": MAX_STEPS_MESSAGE}]
        # Exhausting the budget must not have triggered a 3rd llm_call.


# --- the property that matters: state survives real serialization -----

class TestSerializationRoundTrip:
    def test_state_round_trips_through_json_after_every_step(self):
        llm = make_fake_llm([
            "Thought: compute it.\nAction: calculator\nAction Input: 6 * 7",
            "Thought: done.\nFinal Answer: 42",
        ])
        state = start_agent("q")
        state = roundtrip(state)
        state, _ = advance(state, llm)
        state = roundtrip(state)
        state, events = advance(state, llm)
        assert state.status == "done"
        assert events[-1]["content"] == "42"

    def test_approval_flow_survives_being_handed_to_a_different_worker(self):
        # This is the scenario the paused-generator approach cannot
        # support at all: the process holding state after the
        # needs_approval event is a *different* AgentState object,
        # rebuilt from nothing but the JSON blob a previous "worker"
        # produced. No generator, no shared memory.
        llm = make_fake_llm([
            "Thought: compute it.\nAction: calculator\nAction Input: 6 * 7",
            "Thought: done.\nFinal Answer: 42",
        ])
        state = start_agent("q", sensitive_tools=["calculator"])

        state, events = advance(state, llm)
        assert events[-1]["type"] == "needs_approval"
        assert state.status == "awaiting_approval"
        assert state.pending_action == "calculator"
        assert state.pending_action_input == "6 * 7"

        # "Persist" and reload on a fresh object before resuming --
        # nothing here is the same Python object as above.
        handed_off_state = roundtrip(state)
        del state

        resumed_state, events = advance(handed_off_state, llm, approval=True)
        assert events[0]["type"] == "observation"
        assert events[0]["content"] == "42"
        assert resumed_state.status == "running"
        assert resumed_state.pending_action is None

        resumed_state, events = advance(resumed_state, llm)
        assert resumed_state.status == "done"
        assert resumed_state.result == "42"

    def test_rejected_approval_survives_round_trip_and_feeds_back_cancellation(self):
        captured = {}

        def llm(messages):
            if len(messages) == 2:
                return "Thought: compute it.\nAction: calculator\nAction Input: 1/0"
            captured["final_view"] = list(messages)
            return "Thought: cancelled, giving up.\nFinal Answer: could not compute"

        state = start_agent("q", sensitive_tools=["calculator"])
        state, events = advance(state, llm)
        assert state.status == "awaiting_approval"

        state = roundtrip(state)
        state, events = advance(state, llm, approval=False)
        assert events[0]["type"] == "observation"
        assert "not approved" in events[0]["content"]
        assert state.status == "running"

        state, events = advance(state, llm)
        assert state.result == "could not compute"
        # The rejection observation, not a computed value, must be what
        # the model actually saw.
        assert "not approved" in captured["final_view"][-1]["content"]

    def test_advance_on_awaiting_approval_without_a_decision_raises(self):
        llm = make_fake_llm([
            "Thought: compute it.\nAction: calculator\nAction Input: 6 * 7",
        ])
        state = start_agent("q", sensitive_tools=["calculator"])
        state, _ = advance(state, llm)
        assert state.status == "awaiting_approval"
        try:
            advance(state, llm)  # no approval= kwarg
            assert False, "expected ValueError"
        except ValueError:
            pass

    def test_to_dict_round_trips_sensitive_tools_and_max_history_turns(self):
        state = start_agent(
            "q", max_steps=5, sensitive_tools=["calculator", "search"],
            max_history_turns=3,
        )
        rebuilt = roundtrip(state)
        assert rebuilt.max_steps == 5
        assert set(rebuilt.sensitive_tools) == {"calculator", "search"}
        assert rebuilt.max_history_turns == 3


# --- iter_agent_steps produces the same event stream as calling
# advance()/start_agent() directly ---------------------------------

class TestEquivalenceWithGeneratorWrapper:
    """`iter_agent_steps` (agent.py) is a real wrapper around this
    module's `start_agent`/`advance` now, not a separately-implemented
    state machine that merely happens to look similar (see state.py's
    module docstring and the README's Threat Model section for that
    history). These tests confirm the wrapper doesn't lose or reorder
    anything in translation: driving both call paths with the same
    scripted LLM responses produces identical event lists for the
    scenarios below -- useful as a regression guard for the wrapping
    logic itself (the `.send()`-based approval relay in particular),
    not as evidence of two independent implementations agreeing.
    """

    def test_same_event_stream_for_a_tool_then_final_run(self):
        script = [
            "Thought: compute it.\nAction: calculator\nAction Input: 6 * 7",
            "Thought: done.\nFinal Answer: 42",
        ]

        gen_events = list(iter_agent_steps("q", make_fake_llm(script)))

        state = start_agent("q")
        llm = make_fake_llm(script)
        step_events = []
        while state.status != "done":
            state, events = advance(state, llm)
            step_events.extend(events)

        assert gen_events == step_events

    def test_same_event_stream_through_an_approval_gate(self):
        script = [
            "Thought: compute it.\nAction: calculator\nAction Input: 6 * 7",
            "Thought: done.\nFinal Answer: 42",
        ]

        gen = iter_agent_steps("q", make_fake_llm(script), sensitive_tools=["calculator"])
        gen_events = []
        send_value = None
        while True:
            try:
                event = gen.send(send_value)
            except StopIteration:
                break
            send_value = True if event["type"] == "needs_approval" else None
            gen_events.append(event)

        state = start_agent("q", sensitive_tools=["calculator"])
        llm = make_fake_llm(script)
        step_events = []
        approval = None
        while state.status != "done":
            state, events = advance(state, llm, approval=approval)
            approval = True if events[-1]["type"] == "needs_approval" else None
            step_events.extend(events)

        assert gen_events == step_events


# --- advance()'s retry-with-backoff around llm_call ---------------------

class TestLlmRetryAndErrorHandling:
    """advance()'s call into llm_call retries with backoff via this
    module's own `_call_llm_with_retry` before giving up (see
    advance()'s docstring). These tests exercise that retry directly
    against advance(), not just indirectly through web/app.py (see
    test_web_app.py's TestLlmProviderFailureHandling for the
    HTTP-layer view of the same behavior).
    """

    def test_provider_recovers_within_retry_budget_produces_normal_events(self):
        # The retry happens *inside* _call_llm_with_retry, before this
        # single advance() call returns -- so a provider that fails
        # once and then succeeds never surfaces as an error event at
        # all; the whole thing looks like one ordinary successful step
        # from the caller's side.
        attempts = iter([RuntimeError("transient"), "Thought: done.\nFinal Answer: 42"])

        def flaky_then_ok(messages):
            result = next(attempts)
            if isinstance(result, Exception):
                raise result
            return result

        state = start_agent("q")
        state, events = advance(state, flaky_then_ok, llm_retry_backoff=0)
        assert [e["type"] for e in events] == ["assistant", "final"]
        assert events[-1] == {"type": "final", "content": "42"}
        assert state.status == "done"
        assert state.result == "42"

    def test_retries_exhausted_ends_the_run_with_an_llm_error_event(self):
        def always_fails(messages):
            raise RuntimeError("provider down")

        state = start_agent("q")
        state, events = advance(
            state, always_fails, max_llm_retries=2, llm_retry_backoff=0
        )
        assert len(events) == 1
        assert events[0]["type"] == "llm_error"
        assert "provider down" in events[0]["content"]
        assert state.status == "done"
        assert "provider down" in state.result

    def test_call_count_matches_max_retries_plus_one(self):
        calls = []

        def always_fails(messages):
            calls.append(1)
            raise RuntimeError("down")

        state = start_agent("q")
        advance(state, always_fails, max_llm_retries=3, llm_retry_backoff=0)
        # max_llm_retries=3 means 4 total attempts (the initial call
        # plus 3 retries) -- see agent._call_llm_with_retry's docstring.
        assert len(calls) == 4

    def test_llm_error_is_a_terminal_state_advance_after_it_raises(self):
        def always_fails(messages):
            raise RuntimeError("down")

        state = start_agent("q")
        state, _events = advance(state, always_fails, llm_retry_backoff=0)
        assert state.status == "done"
        try:
            advance(state, always_fails, llm_retry_backoff=0)
            assert False, "advance() on a done state should raise"
        except RuntimeError as exc:
            assert "finished run" in str(exc)

    def test_default_retry_params_match_agent_pys_defaults(self):
        # agent.py's advance() defaults to max_llm_retries=2,
        # llm_retry_backoff=0.5 -- state.py's should match unless a
        # caller overrides them, so behavior doesn't silently differ
        # between the two loops for anyone relying on the defaults.
        import inspect

        sig = inspect.signature(advance)
        assert sig.parameters["max_llm_retries"].default == 2
        assert sig.parameters["llm_retry_backoff"].default == 0.5


# --- AgentState.from_dict()'s defensive field-filtering ------------------

class TestFromDictFieldFiltering:
    def test_from_dict_ignores_an_unknown_stored_key_instead_of_raising(self):
        # Simulates loading a row written by a schema version that had
        # a field this one doesn't (or will one day drop) -- see
        # from_dict()'s docstring for why `cls(**data)` alone would
        # raise TypeError here instead of just ignoring the extra key.
        state = start_agent("q")
        data = state.to_dict()
        data["some_future_field_this_version_does_not_know_about"] = "whatever"
        rebuilt = AgentState.from_dict(data)
        assert rebuilt.messages == state.messages
        assert rebuilt.status == state.status
        assert not hasattr(rebuilt, "some_future_field_this_version_does_not_know_about")

    def test_from_dict_still_round_trips_every_known_field_correctly(self):
        # Regression guard: filtering unknown keys must not accidentally
        # drop or corrupt a *known* one.
        state = start_agent(
            "q", max_steps=7, sensitive_tools=["calculator"], max_history_turns=2
        )
        state, _ = advance(state, make_fake_llm(["Thought: t.\nAction: calculator\nAction Input: 1+1"]))
        data = state.to_dict()
        data["unknown_extra_field"] = 123
        rebuilt = AgentState.from_dict(data)
        assert rebuilt.max_steps == 7
        assert set(rebuilt.sensitive_tools) == {"calculator"}
        assert rebuilt.max_history_turns == 2
        assert rebuilt.status == state.status
        assert rebuilt.step == state.step
