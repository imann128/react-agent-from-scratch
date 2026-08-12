"""Parsing logic for ReAct-style LLM output.

Kept separate from the agent loop (agent.py) so it can be unit-tested
without any LLM or network dependency - see tests/test_parser.py.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional

# Anchored to the start of a line (re.MULTILINE) so that the word
# "Action:" appearing inside a Thought's prose doesn't get matched.
# The original unanchored `re.search(r"Action:\s*(.*)", answer)` would
# false-positive on e.g. "Thought: My next action: check the price."
_ACTION_RE = re.compile(r"^Action:\s*(.+)$", re.MULTILINE)
_ACTION_INPUT_RE = re.compile(r"^Action Input:\s*(.+)$", re.MULTILINE)
_FINAL_ANSWER_RE = re.compile(r"^Final Answer:\s*(.+)$", re.MULTILINE | re.DOTALL)

# Reasoning models (e.g. DeepSeek-R1 served via Hugging Face's router)
# prepend a <think>...</think> block containing the model's internal
# chain-of-thought before the actual ReAct-formatted output. That block
# is free-form prose and can itself contain the literal substrings
# "Action:" or "Final Answer:" while the model is reasoning about the
# format -- so it must be stripped out *before* the Action/Final Answer
# regexes run, not just tolerated by them. DOTALL so a reasoning block
# spanning multiple lines is matched as one block, non-greedy (.*?) so
# a response with two separate <think> blocks doesn't collapse into one
# match spanning both.
_THINK_RE = re.compile(r"<think>(.*?)</think>", re.DOTALL)


@dataclass
class ParsedStep:
    action: Optional[str] = None
    action_input: Optional[str] = None
    final_answer: Optional[str] = None
    reasoning: Optional[str] = None

    @property
    def is_final(self) -> bool:
        return self.final_answer is not None

    @property
    def is_action(self) -> bool:
        return self.action is not None and self.action_input is not None


def parse_step(text: str) -> ParsedStep:
    """Parse a single LLM turn into a ParsedStep.

    Final Answer takes priority over Action: a model that hedges and
    outputs both should be treated as done, not looped forever.
    If neither pattern matches, both fields are None and the caller
    is responsible for handling the malformed-output case.

    If the text contains a <think>...</think> block (reasoning models),
    its contents are extracted into `reasoning` and removed before the
    Action/Final Answer patterns are matched against the remainder, so
    reasoning prose that happens to mention "Action:" or "Final Answer:"
    can't be misparsed as the model's actual decision.
    """
    think_match = _THINK_RE.search(text)
    reasoning = think_match.group(1).strip() if think_match else None
    body = _THINK_RE.sub("", text).strip() if think_match else text

    final_match = _FINAL_ANSWER_RE.search(body)
    if final_match:
        return ParsedStep(final_answer=final_match.group(1).strip(), reasoning=reasoning)

    action_match = _ACTION_RE.search(body)
    input_match = _ACTION_INPUT_RE.search(body)
    if action_match and input_match:
        return ParsedStep(
            action=action_match.group(1).strip(),
            action_input=input_match.group(1).strip(),
            reasoning=reasoning,
        )

    return ParsedStep(reasoning=reasoning)
