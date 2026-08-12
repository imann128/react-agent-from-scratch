"""Reflexion-style self-correction on failure.

Based on Shinn et al., "Reflexion: Language Agents with Verbal
Reinforcement Learning" (2023): when an attempt fails, have the agent
produce a verbal self-critique of *why* it failed, then retry with that
critique as extra guidance, rather than blindly retrying the identical
prompt or just giving up. The paper's version is more elaborate (an
explicit episodic memory of critiques across many attempts); this is a
deliberately small, single-purpose version of the same idea: bounded to
`max_reflections` retries, one critique per retry, no persistent memory
across calls to `run_agent_with_reflection`.

This is a layer on top of `iter_agent_steps`, not a change to the core
loop (same pattern as tracing.py): reflection is a strategy for driving
*multiple* single attempts, and each individual attempt is still the
exact same tested, single-pass ReAct control flow. Keeping it a
separate layer means a bug in reflection logic can't silently change
the behavior of every other caller of `iter_agent_steps`.
"""
from __future__ import annotations

from typing import Any, Dict, List

from .agent import MAX_STEPS_MESSAGE, LLMCall, iter_agent_steps

REFLECTION_PROMPT_TEMPLATE = """
You attempted the task below and did not reach a Final Answer within
{max_steps} steps. Review your own attempt and write a short, concrete
critique of what went wrong -- a mistaken assumption, a tool misused,
a strategy that wasn't converging, or a loop you got stuck in. Do not
restate the task and do not attempt to answer it here; write only the
critique, 2-4 sentences.

Task: {query}

Your attempt:
{transcript}

Critique:
""".strip()


def _format_transcript(events: List[Dict[str, Any]]) -> str:
    """Render a completed iter_agent_steps event list as readable text
    for the reflection prompt -- just the assistant/observation content,
    not the full event-dict structure the model has no reason to see.
    """
    lines = []
    for event in events:
        if event["type"] == "assistant":
            lines.append(f"Step {event['step']}: {event['content']}")
        elif event["type"] == "observation":
            lines.append(f"  Observation: {event['content']}")
        elif event["type"] == "invalid_format":
            lines.append(f"  (Step {event['step']}: output didn't match the expected format)")
    return "\n".join(lines)


def run_agent_with_reflection(
    query: str,
    llm_call: LLMCall,
    max_steps: int = 10,
    max_reflections: int = 1,
    verbose: bool = True,
) -> str:
    """Run the agent; on max_steps exhaustion, reflect and retry.

    Each retry gets the critique appended to the original query as
    extra context, not silently substituted for it -- the model always
    sees what the user actually asked, plus what to do differently.
    Stops as soon as any attempt reaches a Final Answer. If every
    attempt (the original plus `max_reflections` retries) exhausts
    max_steps, returns the same MAX_STEPS_MESSAGE `run_agent` would --
    reflection improves the odds of success, it doesn't guarantee one.

    max_reflections=0 disables reflection entirely and this behaves
    exactly like run_agent (one attempt, no critique call).
    """
    attempt_query = query

    for attempt in range(max_reflections + 1):
        events = list(iter_agent_steps(attempt_query, llm_call, max_steps=max_steps))
        last = events[-1]

        if verbose:
            for event in events:
                if event["type"] == "assistant":
                    print(f"\n--- Step {event['step']} ---\n{event['content']}")
                elif event["type"] == "observation":
                    print(f"Observation: {event['content']}")

        if last["type"] == "final":
            if verbose and attempt > 0:
                print(f"\n(succeeded after {attempt} reflection(s))")
            return last["content"]

        # last["type"] == "max_steps": this attempt failed.
        if attempt == max_reflections:
            return last["content"]  # out of retries; give up like run_agent would

        transcript = _format_transcript(events)
        critique_prompt = REFLECTION_PROMPT_TEMPLATE.format(
            max_steps=max_steps, query=query, transcript=transcript
        )
        critique = llm_call([{"role": "user", "content": critique_prompt}]).strip()
        if verbose:
            print(f"\n--- Reflection after attempt {attempt + 1} ---\n{critique}")

        attempt_query = (
            f"{query}\n\n"
            "(Note: a previous attempt at this exact task failed. Learn "
            f"from this critique of that attempt and do better: {critique})"
        )

    return MAX_STEPS_MESSAGE  # unreachable given the loop above; explicit for clarity
