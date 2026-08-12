"""Execution tracing for the ReAct loop.

Wraps `iter_agent_steps`'s event stream to append one JSON line per
completed step to a trace file - model name, latency, tool called, tool
args, and outcome - without changing `iter_agent_steps` itself or adding
an I/O side effect to the core loop for callers who don't want one.
Tracing is a transparent pass-through layer on top of the same event
stream: `iter_agent_steps_traced` yields the exact same events
`iter_agent_steps` would (same types, same content), so anything that
already consumes `iter_agent_steps` - including `run_agent_with_approval`
and HITL's needs_approval/send() protocol - works unmodified if you swap
in the traced version.
"""
from __future__ import annotations

import json
import logging
import threading
import time
from typing import Any, Dict, Iterable, Iterator, Optional

from .agent import LLMCall, iter_agent_steps

logger = logging.getLogger(__name__)

# One process-wide lock shared by every iter_agent_steps_traced call.
# Without it, two concurrent agent runs writing to the same trace_path
# (or even just two threads sharing a generator loop in a server process)
# can interleave partial `f.write()` calls and corrupt a JSON line -- a
# single open("a") file handle is not itself a synchronization primitive.
# A threading.Lock is enough for one process; multi-process deployments
# (e.g. several gunicorn workers all appending to the same path) still
# need OS-level advisory locking or, better, a shared sink that isn't a
# local file at all (see this module's docstring / README production
# notes for why a local append-only file doesn't survive multi-instance
# deployment in the first place).
_write_lock = threading.Lock()


def iter_agent_steps_traced(
    query: str,
    llm_call: LLMCall,
    trace_path: str,
    model: str = "unknown",
    max_steps: int = 10,
    sensitive_tools: Optional[Iterable[str]] = None,
) -> Iterator[Dict[str, Any]]:
    """Same event stream as iter_agent_steps, plus a side effect: appends
    one JSON line to trace_path each time a step resolves.

    Each line has this shape:
      {"turn": int | None, "model": str, "latency_ms": float | None,
       "tool_called": str | None, "tool_args": str | None,
       "status": "final" | "success" | "error" | "cancelled" |
                  "invalid_format" | "max_steps"}

    latency_ms times from when the step's assistant response was
    requested to when the step fully resolved (tool execution included,
    if any); time spent paused waiting on a needs_approval response is
    excluded, since that's human latency, not model/tool latency.

    This is a generator wrapping a generator: it re-yields whatever
    iter_agent_steps yields (including needs_approval), and forwards
    whatever value the caller .send()s straight through to the
    underlying generator, so HITL approval and tracing compose without
    either needing to know about the other.
    """
    steps = iter_agent_steps(
        query, llm_call, max_steps=max_steps, sensitive_tools=sensitive_tools
    )

    def _write(record: Dict[str, Any]) -> None:
        # A trace sink failure (full disk, read-only mount, permissions)
        # must never take down the agent run itself -- tracing is
        # observability, not core control flow. Log and move on instead
        # of letting an OSError propagate out of this generator and mask
        # whatever event iter_agent_steps actually produced.
        try:
            with _write_lock:
                with open(trace_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(record) + "\n")
        except OSError:
            logger.warning("Failed to write trace record to %s", trace_path, exc_info=True)

    step_started_at: Optional[float] = None
    send_value: Any = None

    while True:
        start = time.perf_counter()
        try:
            event = steps.send(send_value)
        except StopIteration:
            break

        if event["type"] == "assistant":
            step_started_at = start
        elif event["type"] == "needs_approval":
            # Don't let human approval wait time count as latency: after
            # resuming, restart the clock for the rest of this step.
            send_value = yield event
            step_started_at = time.perf_counter()
            continue
        else:
            elapsed_ms = (
                round((time.perf_counter() - step_started_at) * 1000, 1)
                if step_started_at is not None
                else None
            )
            if event["type"] == "observation":
                content = event["content"]
                if content.startswith("Execution cancelled:"):
                    status = "cancelled"
                elif content.startswith("Error:"):
                    status = "error"
                else:
                    status = "success"
                _write({
                    "turn": event["step"],
                    "model": model,
                    "latency_ms": elapsed_ms,
                    "tool_called": event["action"],
                    "tool_args": event["action_input"],
                    "status": status,
                })
            elif event["type"] == "invalid_format":
                _write({
                    "turn": event["step"],
                    "model": model,
                    "latency_ms": elapsed_ms,
                    "tool_called": None,
                    "tool_args": None,
                    "status": "invalid_format",
                })
            elif event["type"] == "final":
                _write({
                    "turn": None,
                    "model": model,
                    "latency_ms": elapsed_ms,
                    "tool_called": None,
                    "tool_args": None,
                    "status": "final",
                })
            elif event["type"] == "max_steps":
                _write({
                    "turn": None,
                    "model": model,
                    "latency_ms": None,
                    "tool_called": None,
                    "tool_args": None,
                    "status": "max_steps",
                })

        send_value = yield event
