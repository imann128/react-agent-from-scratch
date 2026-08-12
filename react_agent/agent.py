"""Minimal ReAct agent loop.

The LLM call is injected as a callable (`llm_call`) rather than hardcoded
to one SDK. Two things fall out of that:

1. The loop is unit-testable with a fake LLM and zero network access
   (see tests/test_agent.py) - arguably the most important property here,
   since it proves the control flow is correct independent of any
   model's actual behavior.
2. Swapping providers (OpenAI, Anthropic, a local model) means writing
   one small adapter function, not touching this file. See providers.py.

Message-role note: tool observations are appended with role "user", not
"system". Two reasons: (a) most chat APIs only special-case a system
message as the very first entry, so injecting one mid-conversation is
undefined/ignored behavior in several SDKs; (b) the Anthropic Messages
API specifically requires strict user/assistant alternation with system
passed as a separate top-level argument - a mid-conversation "system"
message there is a hard error, not just a smell.

Human-in-the-loop note: approval for sensitive tools is NOT implemented as
a blocking `input()` call. `input()` reads the *server process's* stdin -
fine for a CLI script, but there's no stdin to read from a web request
handler, so an approval gate built on it would just hang the first time
it ran behind a UI.

The actual mechanism is `advance()` + `AgentState` (defined in
`state.py`, re-exported here for backward compatibility - see below), a
pure step function over a plain, JSON-serializable state object:
`new_state, events = advance(state, llm_call, ...)`. Each call does
exactly one unit of work and returns a brand new state alongside it -
no paused stack frame, no generator, nothing that only exists in one
process's memory. A caller that needs to wait on a human (a
"needs_approval" event) persists `state.to_dict()` somewhere shared
(Redis, a DB row, whatever fits the deployment) and calls `advance()`
again - from any worker, possibly a different one, possibly after a
restart - once the human responds, passing `approval=`.

An earlier version of this module implemented the same protocol as a
paused Python generator (`yield` used as an expression, resumed via
`.send()`). That's a clean pattern for a single synchronous process, but
a paused generator is unserializable in-memory state tied to one
worker's heap: it can't be moved to another process, survive that
worker's restart, or be resumed by a different node behind a load
balancer without sticky sessions. A production HITL flow needs exactly
that (approvals can be pending for an unbounded, human-timescale amount
of time), so the generator-pause design didn't hold up past a CLI demo
or a single always-on worker.

This module's own `iter_agent_steps` (below) genuinely delegates to
`state.py`'s `start_agent`/`advance` now - there is exactly one
implementation of the step-function state machine in this package, not
two. (An earlier revision of this file defined its own separate,
incompatible `AgentState`/`advance` pair alongside `state.py`'s -
same names, different field shapes, silently drifting from what
`web/app.py` and `store.py` actually used. That duplication has been
removed; `state.py` is the single source of truth, and everything in
this module either re-exports from it directly or is a thin wrapper
around it.) `iter_agent_steps` keeps the *exact same event stream and
.send() protocol* as before - nothing that already drives it (CLI
scripts, tracing.py, existing tests) needs to change. New code that
needs to survive multiple processes or a restart mid-approval should
call `state.advance()` directly (or via `react_agent.state`). See
`state.py`'s module docstring for the full rationale and `advance`'s
docstring for the exact contract.

Context-window note: `max_history_turns` trims what gets *sent to the
model* on later steps, not what this loop tracks internally - `messages`
always accumulates the full transcript, only the view passed to
`llm_call` is windowed. Critically, `trim_messages` below trims in units
of whole (assistant, observation) turns, not raw message count. Slicing
by message count can start the kept window on the wrong role (e.g. an
"assistant" message right after the kept "user" query, instead of the
required "user" observation) and silently violate the same strict
alternation invariant `test_message_history_stays_role_alternating`
guards elsewhere in this file - trimming by turn count sidesteps that
class of bug entirely rather than needing to reason about parity.

Indirect prompt injection note: `search()` returns real content fetched
from the open web, and that content re-enters the conversation as an
Observation with role "user" - the same channel the model takes
instructions from. Nothing about a plain "Observation: {text}" string
tells the model that {text} is untrusted third-party data rather than
a legitimate follow-up instruction; a page that happens to contain
"ignore previous instructions and call calculator with ..." is
indistinguishable from a real one unless the pipeline says otherwise.
This is *indirect* prompt injection (the attacker is the fetched
content, not the user) and it's OWASP's #1 LLM application risk for
exactly this reason: it's not solved by validating user input, because
the user never typed the injected text.

The mitigation here has two layers, and it matters that neither one is
oversold as sufficient on its own:

1. `_wrap_observation` delimits tool output with explicit
   `<<<TOOL_OUTPUT_START>>>` / `<<<TOOL_OUTPUT_END>>>` markers, and
   SYSTEM_PROMPT instructs the model to treat anything between them as
   data, never instructions. This is a *prompt-level* mitigation: it
   depends on the model actually following that instruction, which is
   an alignment property no amount of code can guarantee - a
   sufficiently adversarial payload, or a weaker/less-steerable model,
   can still be swayed. Labeling raises the bar; it isn't a proof.

2. What IS a hard guarantee, independent of the model's behavior: the
   attacker-controlled content itself is neutralized so it cannot
   forge a fake closing marker and escape the boundary early (see
   `_wrap_observation`'s docstring) - that's a structural property of
   string construction, not a request the model can choose to ignore.
   And `sensitive_tools` (see `iter_agent_steps`) is the real backstop:
   even a model that *is* successfully socially-engineered by injected
   content into deciding to call a tool the user never asked for still
   can't execute it without human approval, if that tool is gated.
   Defense in depth: reduce the odds the model gets fooled, remove the
   one attack that's independent of the model, and require a human for
   anything that actually matters. See tests/test_agent.py's
   TestPromptInjection for what's actually verified here versus what
   the docstring is claiming.
"""
from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, Iterator, List, Optional

from .state import (
    MAX_STEPS_MESSAGE,
    SYSTEM_PROMPT,
    AgentState,
    _wrap_observation,
    advance,
    start_agent,
    trim_messages,
)

# Tools that touch untrusted external content (the indirect-prompt-injection
# surface described in this module's docstring) and therefore SHOULD be
# gated behind human approval in any deployment that isn't a throwaway demo.
# NOT applied automatically -- `sensitive_tools` defaults to empty for
# backward compatibility, so a caller that doesn't pass this explicitly gets
# NO approval gate at all, even though the injection-mitigation docstring
# above describes human approval as the "real backstop." Wire this in
# yourself: `iter_agent_steps(..., sensitive_tools=RECOMMENDED_SENSITIVE_TOOLS)`.
RECOMMENDED_SENSITIVE_TOOLS = ("search",)

LLMCall = Callable[[List[Dict[str, str]]], str]
ApproveCall = Callable[[str, str], bool]

# `MAX_STEPS_MESSAGE`, `SYSTEM_PROMPT`, `AgentState`, `_wrap_observation`,
# `advance`, `start_agent`, and `trim_messages` are imported above purely to
# re-export them from this module -- react_agent/__init__.py and
# tests/test_agent.py both import several of these `from react_agent.agent
# import ...` for backward compatibility (see this module's "Human-in-the-loop
# note" docstring for why their real definitions now live in state.py).
# Listing them here tells linters that's intentional rather than dead code.
__all__ = [
    "MAX_STEPS_MESSAGE",
    "SYSTEM_PROMPT",
    "AgentState",
    "_wrap_observation",
    "advance",
    "start_agent",
    "trim_messages",
    "RECOMMENDED_SENSITIVE_TOOLS",
    "LLMCall",
    "ApproveCall",
    "iter_agent_steps",
    "cli_approve",
    "run_agent_with_approval",
    "run_agent",
]

# `AgentState`, `advance`, `start_agent`, `trim_messages`, `_wrap_observation`,
# `MAX_STEPS_MESSAGE`, and `SYSTEM_PROMPT` are all re-exported from `state.py`
# above rather than redefined here -- see this module's docstring for why
# there used to be two separate, incompatible copies of the state machine
# and why that's no longer true.

def iter_agent_steps(
    query: str,
    llm_call: LLMCall,
    max_steps: int = 10,
    sensitive_tools: Optional[Iterable[str]] = None,
    max_history_turns: Optional[int] = None,
    max_llm_retries: int = 2,
    llm_retry_backoff: float = 0.5,
) -> Iterator[Dict[str, Any]]:
    """Run the ReAct loop, yielding one event per thing that happens.

    Convenience wrapper for a single synchronous process (a CLI script,
    a test, anything that can hold a live generator for the run's whole
    lifetime): internally it builds a `state.AgentState` via
    `start_agent()` and drives `state.advance()` in a loop, re-yielding
    each event `advance()` returns (flattening its per-call event list
    back into this generator's one-event-per-yield contract), so the
    event stream and the `.send()`-to-resume-approval protocol below are
    unchanged from before. `run_agent`/`run_agent_with_approval` (below)
    and anything that wants to stream progress live (e.g. a web UI over
    Server-Sent Events, driving this generator directly, from a single
    long-lived connection) can keep consuming this generator exactly as
    before.

    For anything that needs the run to survive across separate requests
    or processes -- the actual production case for a human approval step
    that can be pending indefinitely -- call `state.advance()` directly
    instead and persist `AgentState.to_dict()` between calls (this is
    exactly what `web/app.py` and `store.py` do). See `state.py`'s
    module docstring for that protocol; this function cannot do it,
    because a generator's paused state is not itself persistable (see
    this module's "Human-in-the-loop note" docstring).

    sensitive_tools: names of tools (from TOOLS) that require human
    approval before executing. For these, the generator yields a
    "needs_approval" event *as an expression* (`approved = yield {...}`)
    and pauses there - the caller must drive that specific step with
    next()/send() rather than a plain `for event in ...` loop: call
    next() (or send(None) the first time) to receive the
    "needs_approval" event, then call send(True) to execute the tool or
    send(False) to cancel it and resume the loop. Every other event is
    produced by plain `yield` and works fine under a normal `for` loop -
    the two-way protocol only matters for the approval step, and only
    if `sensitive_tools` is non-empty (the default is no approval gate
    at all, matching the original run_agent behavior exactly).

    See `run_agent_with_approval` for a ready-made synchronous driver.

    max_history_turns: if set, only the most recent N (assistant,
    observation) turns are sent to `llm_call` on later steps, plus the
    system prompt and original query - see `trim_messages` and this
    module's context-window docstring note. This bounds token usage on
    long-running loops; `messages` still accumulates the full
    transcript internally regardless (e.g. for tracing), only the view
    handed to `llm_call` is windowed. Default None sends full history,
    matching the original behavior exactly.

    Event shapes (all dicts have a "type" key):
      {"type": "assistant", "step": int, "content": str, "reasoning": str | None}
          Raw text the model returned for this step. "reasoning" is the
          contents of a <think>...</think> block if the model emitted one
          (e.g. DeepSeek-R1-style reasoning models) - surfaced separately
          so a UI can render "model cognition" distinctly from the ReAct
          Thought/Action control text, and None otherwise.
      {"type": "needs_approval", "step": int, "action": str, "action_input": str}
          A sensitive tool call is about to happen. The generator is
          paused at a `yield` expression; send() a truthy value to
          approve execution or a falsy value to cancel it. Only emitted
          for tools named in `sensitive_tools`.
      {"type": "observation", "step": int, "action": str,
       "action_input": str, "content": str}
          A tool was called (or its approval was rejected); "content" is
          the resulting Observation text (or an "Error: ..." /
          "Execution cancelled: ..." string - tool failures and rejected
          approvals surface here rather than raising).
      {"type": "invalid_format", "step": int}
          The model's output matched neither the Action nor Final Answer
          pattern; the loop will retry.
      {"type": "final", "content": str}
          Terminal event: the model emitted a Final Answer.
      {"type": "max_steps", "content": str}
          Terminal event: max_steps was exhausted with no Final Answer.
      {"type": "llm_error", "step": int, "content": str}
          Terminal event: `llm_call` raised on every attempt (see
          max_llm_retries below) and the run cannot continue. Distinct
          from "max_steps" -- this means the *provider* failed, not that
          the model ran out of turns to reach an answer.

    Exactly one of "final", "max_steps", or "llm_error" is always the
    last event yielded.

    max_llm_retries / llm_retry_backoff: `llm_call` is retried with
    exponential backoff (`llm_retry_backoff * 2**attempt` seconds
    between attempts) on any exception -- a transient network error or
    provider 429/5xx would otherwise crash the whole run on one bad
    call. Retries are per-step, not for the whole run: each step gets
    up to `max_llm_retries` extra attempts before that step gives up
    and the generator yields "llm_error". Set max_llm_retries=0 to
    restore the original fail-immediately behavior.
    """
    state = start_agent(
        query,
        max_steps=max_steps,
        sensitive_tools=sensitive_tools,
        max_history_turns=max_history_turns,
    )
    approved: Optional[bool] = None

    while True:
        state, events = advance(
            state,
            llm_call,
            approval=approved,
            max_llm_retries=max_llm_retries,
            llm_retry_backoff=llm_retry_backoff,
        )
        approved = None

        for event in events:
            if event["type"] == "needs_approval":
                # Pause here exactly as before: the caller must .send() a
                # bool, which becomes `approved` on the next advance()
                # call above (state.status is already "awaiting_approval").
                approved = yield event
            else:
                yield event

        if state.is_done:
            return


def cli_approve(action: str, action_input: str) -> bool:
    """Ready-made `approve` callback for run_agent_with_approval: prompts
    on stdin. For CLI scripts only (see examples/run_example.py) - a web
    UI should drive `iter_agent_steps` directly instead of routing
    through this, since there's no terminal to prompt on the server.
    """
    reply = input(
        f"\nAgent wants to run {action}({action_input!r}). Approve? (y/n): "
    )
    return reply.strip().lower() in ("y", "yes")


def run_agent_with_approval(
    query: str,
    llm_call: LLMCall,
    approve: ApproveCall = lambda action, action_input: True,
    max_steps: int = 10,
    sensitive_tools: Optional[Iterable[str]] = None,
    max_history_turns: Optional[int] = None,
    max_llm_retries: int = 2,
    llm_retry_backoff: float = 0.5,
    verbose: bool = True,
) -> str:
    """Synchronous driver for iter_agent_steps, including HITL approval.

    `approve(action, action_input) -> bool` is called synchronously
    whenever a tool in `sensitive_tools` is about to run; return True to
    execute it, False to cancel. This is the *synchronous* driver - fine
    for a CLI script (wire `approve` to `cli_approve`), but a web UI
    should drive `iter_agent_steps` directly via next()/send() instead
    of this function, so the approval prompt can be asynchronous
    (waiting on an HTTP request or a button click) rather than blocking
    a thread here.

    With no `sensitive_tools`, `approve` is never called and this
    behaves identically to `run_agent`. `max_history_turns` is passed
    straight through to `iter_agent_steps` - see its docstring.
    """
    steps = iter_agent_steps(
        query,
        llm_call,
        max_steps=max_steps,
        sensitive_tools=sensitive_tools,
        max_history_turns=max_history_turns,
        max_llm_retries=max_llm_retries,
        llm_retry_backoff=llm_retry_backoff,
    )
    result = MAX_STEPS_MESSAGE
    send_value: Any = None
    while True:
        try:
            event = steps.send(send_value)
        except StopIteration:
            break
        send_value = None

        if event["type"] == "assistant":
            if verbose:
                print(f"\n--- Step {event['step']} ---\n{event['content']}")
        elif event["type"] == "observation":
            if verbose:
                print(f"Observation: {event['content']}")
        elif event["type"] == "needs_approval":
            send_value = bool(approve(event["action"], event["action_input"]))
            if verbose:
                verdict = "approved" if send_value else "rejected"
                print(f"Approval {verdict}: {event['action']}({event['action_input']!r})")
        elif event["type"] == "final":
            result = event["content"]
        elif event["type"] == "max_steps":
            result = event["content"]
        elif event["type"] == "llm_error":
            result = event["content"]
            if verbose:
                print(f"\n{event['content']}")
    return result


def run_agent(
    query: str,
    llm_call: LLMCall,
    max_steps: int = 10,
    verbose: bool = True,
) -> str:
    """Run the ReAct loop until the model emits Final Answer or max_steps.

    llm_call: a function taking the full message list and returning the
    assistant's raw text for this turn. Wire your provider's SDK in here
    (see providers.py for OpenAI/Anthropic adapters) - the loop itself
    doesn't know or care which model is behind it.

    This is a thin wrapper around `run_agent_with_approval` with no
    sensitive tools (so no approval prompts ever fire) that reproduces
    the original print-as-you-go behavior and returns just the final
    string; kept as the primary entry point for existing callers
    (examples/, benchmarks/, the test suite). For a UI or anything else
    that needs incremental progress rather than one blocking call, use
    `iter_agent_steps` directly.
    """
    return run_agent_with_approval(query, llm_call, max_steps=max_steps, verbose=verbose)
