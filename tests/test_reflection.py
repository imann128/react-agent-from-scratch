"""Tests for reflection.py.

The scripted fake LLM below responds strictly in call order, since a
run of run_agent_with_reflection makes a deterministic sequence of
llm_call invocations: N calls for a failed attempt, 1 call for the
critique, then more calls for the retry attempt. Encoding responses as
a flat ordered list (rather than branching on message content) keeps
each test's script directly readable as "this is the exact sequence of
things the model says," matching the pattern in test_agent.py.
"""
from __future__ import annotations

from react_agent.agent import MAX_STEPS_MESSAGE
from react_agent.reflection import run_agent_with_reflection


def make_scripted_llm(responses, record_calls=None):
    responses = iter(responses)

    def call(messages):
        if record_calls is not None:
            record_calls.append(list(messages))
        return next(responses)

    return call


ALWAYS_THINKING = "Thought: still thinking, no decision yet."


def test_no_reflection_when_first_attempt_succeeds():
    calls = []
    llm = make_scripted_llm([
        "Thought: compute it.\nAction: calculator\nAction Input: 2 + 2",
        "Thought: done.\nFinal Answer: 4",
    ], record_calls=calls)

    result = run_agent_with_reflection("what is 2+2", llm, max_reflections=2, verbose=False)

    assert result == "4"
    # Exactly 2 calls: no critique call was ever made, since nothing failed.
    assert len(calls) == 2


def test_reflects_and_succeeds_on_retry():
    max_steps = 2
    calls = []
    llm = make_scripted_llm([
        # Attempt 1: exhausts max_steps=2 without a Final Answer.
        ALWAYS_THINKING,
        ALWAYS_THINKING,
        # Critique call (single-message prompt).
        "The agent looped without ever calling a tool. It should use "
        "the calculator tool for arithmetic instead of just thinking.",
        # Attempt 2: succeeds immediately.
        "Thought: compute it.\nAction: calculator\nAction Input: 3 * 3",
        "Thought: done.\nFinal Answer: 9",
    ], record_calls=calls)

    result = run_agent_with_reflection(
        "what is 3*3", llm, max_steps=max_steps, max_reflections=1, verbose=False
    )

    assert result == "9"
    # 2 (failed attempt) + 1 (critique) + 2 (successful attempt) = 5
    assert len(calls) == 5


def test_critique_call_receives_transcript_and_original_query():
    max_steps = 2
    calls = []
    llm = make_scripted_llm([
        ALWAYS_THINKING,
        ALWAYS_THINKING,
        "Use the calculator next time.",
        "Thought: done.\nFinal Answer: ok",
    ], record_calls=calls)

    run_agent_with_reflection(
        "solve this specific task", llm, max_steps=max_steps, max_reflections=1, verbose=False
    )

    critique_call_messages = calls[2]  # 0-indexed: calls[0],[1] are the failed attempt
    assert len(critique_call_messages) == 1  # single-message critique prompt, not full history
    critique_prompt = critique_call_messages[0]["content"]
    assert "solve this specific task" in critique_prompt
    assert ALWAYS_THINKING in critique_prompt  # the failed transcript is included
    assert "Critique:" in critique_prompt


def test_retry_query_includes_original_query_and_critique_text():
    max_steps = 2
    calls = []
    llm = make_scripted_llm([
        ALWAYS_THINKING,
        ALWAYS_THINKING,
        "Try calling the calculator tool instead of just thinking.",
        "Thought: done.\nFinal Answer: ok",
    ], record_calls=calls)

    run_agent_with_reflection(
        "original task text", llm, max_steps=max_steps, max_reflections=1, verbose=False
    )

    retry_first_call_messages = calls[3]  # first call of the second attempt
    retry_query = retry_first_call_messages[1]["content"]  # index 1: the user-query message
    assert "original task text" in retry_query
    assert "Try calling the calculator tool instead of just thinking." in retry_query


def test_gives_up_after_max_reflections_exhausted():
    max_steps = 2
    calls = []
    # Every attempt fails; only 1 critique call should ever happen for
    # max_reflections=1 (no point critiquing after the final attempt).
    llm = make_scripted_llm([
        ALWAYS_THINKING, ALWAYS_THINKING,          # attempt 1 (fails)
        "critique after attempt 1",                 # 1 critique
        ALWAYS_THINKING, ALWAYS_THINKING,          # attempt 2 (fails, no more retries left)
    ], record_calls=calls)

    result = run_agent_with_reflection(
        "unsolvable task", llm, max_steps=max_steps, max_reflections=1, verbose=False
    )

    assert result == MAX_STEPS_MESSAGE
    assert len(calls) == 5  # exactly as scripted -- no extra critique call after attempt 2


def test_max_reflections_zero_never_calls_critique():
    calls = []
    llm = make_scripted_llm([ALWAYS_THINKING, ALWAYS_THINKING], record_calls=calls)

    result = run_agent_with_reflection(
        "task", llm, max_steps=2, max_reflections=0, verbose=False
    )

    assert result == MAX_STEPS_MESSAGE
    assert len(calls) == 2  # just the single attempt, no critique call at all


def test_multiple_reflections_can_each_retry():
    max_steps = 1
    calls = []
    llm = make_scripted_llm([
        ALWAYS_THINKING,                    # attempt 1 fails
        "critique 1",                        # reflection 1
        ALWAYS_THINKING,                    # attempt 2 fails
        "critique 2",                        # reflection 2
        "Thought: done.\nFinal Answer: finally",  # attempt 3 succeeds
    ], record_calls=calls)

    result = run_agent_with_reflection(
        "task", llm, max_steps=max_steps, max_reflections=2, verbose=False
    )

    assert result == "finally"
    assert len(calls) == 5
