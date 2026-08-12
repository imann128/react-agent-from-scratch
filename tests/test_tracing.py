"""Tests for tracing.py.

iter_agent_steps_traced is meant to be a transparent pass-through: same
events as iter_agent_steps, plus a JSONL side effect. These tests check
both halves independently -- that the event stream is unchanged, and
that the trace file contains the right records -- since a bug could
break either one without the other.
"""
from __future__ import annotations

import json

from react_agent.agent import iter_agent_steps
from react_agent.tracing import iter_agent_steps_traced


def make_fake_llm(responses):
    responses = iter(responses)

    def call(messages):
        return next(responses)

    return call


def read_trace(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_traced_events_match_untraced_events(tmp_path):
    trace_path = tmp_path / "trace.jsonl"

    def make_responses():
        return [
            "Thought: compute it.\nAction: calculator\nAction Input: 6 * 7",
            "Thought: done.\nFinal Answer: 42",
        ]

    plain_events = list(iter_agent_steps("q", make_fake_llm(make_responses())))
    traced_events = list(
        iter_agent_steps_traced("q", make_fake_llm(make_responses()), str(trace_path))
    )
    assert plain_events == traced_events


def test_trace_file_has_one_record_per_resolved_step(tmp_path):
    trace_path = tmp_path / "trace.jsonl"
    llm = make_fake_llm([
        "Thought: compute it.\nAction: calculator\nAction Input: 6 * 7",
        "Thought: done.\nFinal Answer: 42",
    ])
    list(iter_agent_steps_traced("q", llm, str(trace_path), model="test-model"))

    records = read_trace(trace_path)
    # one record for the tool call (turn 1), one for the final answer
    assert len(records) == 2
    assert records[0]["status"] == "success"
    assert records[0]["tool_called"] == "calculator"
    assert records[0]["tool_args"] == "6 * 7"
    assert records[0]["model"] == "test-model"
    assert records[1]["status"] == "final"


def test_trace_records_tool_error_status(tmp_path):
    trace_path = tmp_path / "trace.jsonl"
    llm = make_fake_llm([
        "Thought: bad math.\nAction: calculator\nAction Input: 1/0",
        "Thought: giving up.\nFinal Answer: cannot compute",
    ])
    list(iter_agent_steps_traced("q", llm, str(trace_path)))

    records = read_trace(trace_path)
    assert records[0]["status"] == "error"
    assert records[0]["tool_called"] == "calculator"


def test_trace_records_invalid_format(tmp_path):
    trace_path = tmp_path / "trace.jsonl"
    llm = make_fake_llm([
        "no valid format here",
        "Thought: ok.\nFinal Answer: done",
    ])
    list(iter_agent_steps_traced("q", llm, str(trace_path)))

    records = read_trace(trace_path)
    assert records[0]["status"] == "invalid_format"
    assert records[0]["tool_called"] is None


def test_trace_records_max_steps(tmp_path):
    trace_path = tmp_path / "trace.jsonl"
    llm = make_fake_llm(["Thought: still thinking..."] * 5)
    list(iter_agent_steps_traced("q", llm, str(trace_path), max_steps=2))

    records = read_trace(trace_path)
    assert records[-1]["status"] == "max_steps"


def test_trace_latency_is_nonnegative_number(tmp_path):
    trace_path = tmp_path / "trace.jsonl"
    llm = make_fake_llm([
        "Thought: compute it.\nAction: calculator\nAction Input: 1 + 1",
        "Thought: done.\nFinal Answer: 2",
    ])
    list(iter_agent_steps_traced("q", llm, str(trace_path)))

    records = read_trace(trace_path)
    for record in records:
        assert record["latency_ms"] is None or record["latency_ms"] >= 0


def test_trace_composes_with_hitl_approval(tmp_path):
    # Drives the traced generator manually via send(), same protocol as
    # iter_agent_steps itself, proving needs_approval passes through the
    # tracing wrapper unmodified and the underlying tool still only runs
    # after approval.
    trace_path = tmp_path / "trace.jsonl"
    llm = make_fake_llm([
        "Thought: compute it.\nAction: calculator\nAction Input: 6 * 7",
        "Thought: done.\nFinal Answer: 42",
    ])
    gen = iter_agent_steps_traced(
        "q", llm, str(trace_path), sensitive_tools=["calculator"]
    )

    assistant_event = gen.send(None)
    assert assistant_event["type"] == "assistant"

    approval_event = gen.send(None)
    assert approval_event["type"] == "needs_approval"

    observation_event = gen.send(True)
    assert observation_event["type"] == "observation"
    assert observation_event["content"] == "42"

    records = read_trace(trace_path)
    assert records[0]["status"] == "success"
    assert records[0]["tool_called"] == "calculator"


def test_trace_write_failure_does_not_crash_the_run(tmp_path, caplog):
    # trace_path pointing at a directory (not a file) makes every open(path, "a")
    # raise IsADirectoryError, an OSError subclass -- standing in for a full
    # disk, a read-only mount, or a permissions error in production. Tracing
    # is observability, not core control flow: a sink failure must be logged
    # and swallowed, never allowed to take down the agent run itself.
    bad_trace_path = tmp_path / "not_a_file"
    bad_trace_path.mkdir()

    llm = make_fake_llm([
        "Thought: compute it.\nAction: calculator\nAction Input: 1 + 1",
        "Thought: done.\nFinal Answer: 2",
    ])

    import logging

    with caplog.at_level(logging.WARNING):
        events = list(iter_agent_steps_traced("q", llm, str(bad_trace_path)))

    # The run itself completes normally, with the exact same events as the
    # untraced loop -- a broken trace sink is invisible to the actual result.
    assert events[-1] == {"type": "final", "content": "2"}
    assert any("Failed to write trace record" in record.message for record in caplog.records)
