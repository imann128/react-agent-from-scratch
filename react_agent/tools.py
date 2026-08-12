"""Tool implementations for the ReAct agent.

Design choices worth flagging explicitly (this is the primary attack
surface in this project, since it's the one place freeform model text
becomes executed logic):

1. The calculator does NOT use eval(). `eval(expr, {"__builtins__": {}}, {})`
   looks sandboxed but isn't - you can still reach builtins via attribute
   chains like `().__class__.__base__.__subclasses__()`. Instead we parse
   to an AST and only walk a whitelist of numeric/operator node types;
   anything else (names, calls, attribute access, subscripts) raises
   ValueError before any code runs.

2. The AST whitelist alone does not bound *cost* - only *what kind* of
   code can run. `9**9**9` (right-associative, so `9**(9**9)`) contains
   only whitelisted node types and still tries to materialize a ~370
   million digit integer, which hangs the process and can exhaust
   memory. Two bounds close this: any exponent above _MAX_EXPONENT is
   rejected before `**` runs (catches the single-step blow-up), and any
   intermediate int result above _MAX_INT_BITS is rejected after each
   operation (catches blow-up from compounding smaller exponents, e.g.
   nested `**` chains that each individually look small).

3. Python constant-folds `True`/`False`/`None` into `ast.Constant` nodes,
   and `bool` is a subclass of `int` - so `isinstance(node.value, (int,
   float))` alone treats `True`/`False` as valid numeric literals
   (`calculator("True")` would return `True`). Booleans are excluded
   explicitly so the calculator's accepted grammar matches what its
   docstring promises: numbers and arithmetic operators, nothing else.

4. The search tool hits a real API rather than returning a canned
   string. With TAVILY_API_KEY set, it uses Tavily's /search endpoint
   (built for LLM agents, includes a synthesized answer). Without a
   key, it falls back to DuckDuckGo's free, no-auth Instant Answer
   endpoint, whose coverage is limited to topics DDG has an abstract
   for (companies, concepts, definitions) and can resolve a natural-
   language question to the wrong entity entirely (see
   _search_via_ddg's docstring) - it will NOT reliably return live
   figures like a current stock price either way. That's a genuine
   limitation, not a bug, so it's surfaced in the docstring rather than
   papered over.

5. Tool input is validated through a Pydantic model before the tool body
   runs at all. The wire format from the model is still a single raw
   string per parser.py's Action Input line (that format is unchanged,
   still tested, and still what the SYSTEM_PROMPT documents) - Pydantic
   isn't parsing structured JSON args here, it's guarding the shape of
   that string (non-empty, bounded length) with a single, consistent,
   named failure mode instead of each tool re-inventing ad hoc checks.
   A validation failure raises ValueError, so it flows through the same
   "tool exceptions become Observations, not crashes" path in agent.py
   as any other tool error - no special-casing needed there.
"""
from __future__ import annotations

import ast
import math
import operator
import os
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Callable, Dict, Iterator, Type

import requests
from pydantic import BaseModel, Field, ValidationError

from . import memory as memory_module

# --- Calculator ----------------------------------------------------------

_ALLOWED_OPERATORS: Dict[type, Callable] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

# Bounds against ** as a resource-exhaustion vector (see design note #2
# above). Both are generous for any legitimate arithmetic expression -
# they exist purely to fail fast on adversarial input instead of hanging.
_MAX_EXPONENT = 1_000
_MAX_INT_BITS = 100_000  # ~30,000 decimal digits


class CalculatorInput(BaseModel):
    expression: str = Field(
        min_length=1,
        max_length=2_000,
        description=(
            "Evaluates arithmetic expressions"
        ),
    )


def calculator(expr: str) -> float:
    """Evaluate an arithmetic expression without eval().

    Supports + - * / % ** and parentheses. '^' is also accepted as an
    alias for '**' (exponentiation) -- see the note above _eval_node's
    call site below for why that's a string-level translation rather
    than a grammar change. Anything outside that grammar (names,
    function calls, attribute/subscript access, real bitwise operators)
    raises ValueError instead of silently executing. Exponents and
    intermediate results are also bounded (see module docstring) so a
    payload like "9**9**9" fails fast rather than hanging the process.
    """
    try:
        validated = CalculatorInput(expression=expr)
    except ValidationError as exc:
        raise ValueError(f"Invalid calculator input: {exc}") from exc
    # In Python, '^' is bitwise XOR, not exponentiation -- but nobody
    # typing an expression into a calculator tool means XOR by '^', they
    # mean "to the power of" (standard calculator/math notation, and
    # what every other four-function calculator does with that key).
    # Translating the *string* before parsing -- rather than adding
    # ast.BitXor to _ALLOWED_OPERATORS -- keeps the security boundary
    # identical: this still only ever executes '**' under the hood, it
    # never gains the ability to run real bitwise XOR.
    normalized_expression = validated.expression.replace("^", "**")
    try:
        node = ast.parse(normalized_expression, mode="eval").body
    except SyntaxError as exc:
        raise ValueError(f"Not a valid expression: {expr!r}") from exc
    return _eval_node(node)


def _check_bounds(value):
    """Reject results too large/degenerate to be a legitimate answer."""
    if isinstance(value, int) and not isinstance(value, bool):
        if value.bit_length() > _MAX_INT_BITS:
            raise ValueError(
                f"Result too large ({value.bit_length()} bits > "
                f"{_MAX_INT_BITS} limit); refusing to compute."
            )
    elif isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"Result is not a finite number: {value!r}")
    return value


def _eval_node(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        if isinstance(node.value, bool):
            raise ValueError(f"Unsupported expression element: {ast.dump(node)}")
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _ALLOWED_OPERATORS:
        left = _eval_node(node.left)
        right = _eval_node(node.right)
        if isinstance(node.op, ast.Pow) and abs(right) > _MAX_EXPONENT:
            raise ValueError(
                f"Exponent too large ({right!r} > {_MAX_EXPONENT} limit); "
                "refusing to compute."
            )
        result = _ALLOWED_OPERATORS[type(node.op)](left, right)
        return _check_bounds(result)
    if isinstance(node, ast.UnaryOp) and type(node.op) in _ALLOWED_OPERATORS:
        return _check_bounds(_ALLOWED_OPERATORS[type(node.op)](_eval_node(node.operand)))
    raise ValueError(f"Unsupported expression element: {ast.dump(node)}")


# --- Search ----------------------------------------------------------

class SearchInput(BaseModel):
    query: str = Field(
        min_length=1,
        max_length=500,
        description="Topic or fact to look up, e.g. 'capital of France'.",
    )


# Upper bound on the text handed back to the agent loop. Without this, a
# single DDG abstract of unusual length re-enters the conversation via
# `_wrap_observation` and stays in `messages` for every subsequent turn of
# the run (trim_messages only drops whole old turns, not the size of a kept
# one) -- an easy, unintentional way to blow the context window or run up
# token cost from one oversized tool result. This is a resource bound, not
# a correctness concern: DDG abstracts are normally well under this.
_MAX_RESULT_CHARS = 4_000


def _truncate(text: str, limit: int = _MAX_RESULT_CHARS) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"... [truncated, {len(text) - limit} more characters omitted]"


def search(query: str, timeout: float = 5.0) -> str:
    """Look up a topic or fact.

    Uses Tavily's /search API (a proper search engine built for LLM
    agents, not a keyword-topic lookup) if TAVILY_API_KEY is set in the
    environment -- read at call time, not import time, the same pattern
    as REACT_AGENT_HF_MODEL in web/llm.py, so tests can monkeypatch it
    and a deployment can set/unset it without a code change. Falls back
    to DuckDuckGo's free, no-key Instant Answer API otherwise (see
    _search_via_ddg's own docstring for that path's real limitations --
    it's a Wikipedia-abstract topic lookup, not general-purpose search,
    which is why free-text questions can resolve to the wrong entity).

    Neither path ever fabricates an answer: both return an explicit
    "no result" string when nothing is found. Results longer than
    _MAX_RESULT_CHARS are truncated (see its comment) before being
    returned.
    """
    try:
        query = SearchInput(query=query).query
    except ValidationError as exc:
        raise ValueError(f"Invalid search input: {exc}") from exc

    tavily_key = os.environ.get("TAVILY_API_KEY")
    if tavily_key:
        return _search_via_tavily(query, tavily_key, timeout)
    return _search_via_ddg(query, timeout)


def _search_via_tavily(query: str, api_key: str, timeout: float) -> str:
    """Query Tavily's /search endpoint.

    Requests a short LLM-synthesized `answer` (include_answer="basic")
    plus a few raw results as a fallback if no answer comes back. The
    API key is sent only as a Bearer token in the Authorization header,
    never in the URL/query string, so it can't end up in server logs or
    browser history the way a query-param key would.
    """
    try:
        resp = requests.post(
            "https://api.tavily.com/search",
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json={
                "query": query,
                "search_depth": "basic",
                "include_answer": "basic",
                "max_results": 3,
            },
            timeout=timeout,
        )
        resp.raise_for_status()
    except requests.RequestException as exc:
        return f"Search failed: {exc}"

    data = resp.json()
    answer = data.get("answer")
    if answer:
        return _truncate(answer)

    for result in data.get("results") or []:
        content = result.get("content")
        if content:
            title = result.get("title") or result.get("url") or "result"
            return _truncate(f"{title}: {content}")

    return f"No result found for {query!r}."


def _search_via_ddg(query: str, timeout: float) -> str:
    """Query DuckDuckGo's Instant Answer API (no API key required).

    Returns the abstract for the query's topic if DDG has one, else the
    first related-topic snippet, else an explicit "no result" string.
    This is a keyword/topic-entity lookup against Wikipedia-style
    abstracts, not a question-answering system -- natural-language
    questions ("What is the capital of Pakistan?") can resolve to the
    wrong entity (e.g. a strongly-indexed related city) because DDG is
    matching on tokens, not intent. Bare-topic queries ("capital of
    Pakistan") match its intended usage far more reliably.
    """
    try:
        resp = requests.get(
            "https://api.duckduckgo.com/",
            params={"q": query, "format": "json", "no_html": 1, "skip_disambig": 1},
            timeout=timeout,
        )
        resp.raise_for_status()
    except requests.RequestException as exc:
        return f"Search failed: {exc}"

    data = resp.json()
    abstract = data.get("AbstractText")
    if abstract:
        return _truncate(abstract)

    for topic in data.get("RelatedTopics") or []:
        if isinstance(topic, dict) and topic.get("Text"):
            return _truncate(topic["Text"])

    return f"No instant answer found for {query!r}."


# --- Memory (recall / remember) -------------------------------------

# Path to the sqlite file backing the memory tools below. Overridable via
# REACT_AGENT_MEMORY_DB (read once at import time, same pattern as
# RUNS_DB_PATH in web/app.py) so a deployment can point this somewhere
# durable without code changes. Tests override the module attribute
# directly via monkeypatch rather than the env var, since the value is
# already baked in by the time a test imports this module.
DEFAULT_MEMORY_STORE = os.environ.get("REACT_AGENT_MEMORY_DB", "agent_memory.db")

# Which memory.py namespace remember()/recall() read and write, for the
# *current* tool call. A ContextVar rather than a plain module-level
# string because `TOOLS["recall"]`/`TOOLS["remember"]` are called through
# the single-arg `Callable[[str], object]` contract every other tool in
# this dict uses (see agent.py's/state.py's dispatch: `tool_fn(action_input)`,
# one positional string, nothing else) -- there's no parameter slot to
# thread a caller identity through without breaking that contract for
# every tool, not just these two. `web/app.py` sets this per-request (see
# its `X-Memory-Namespace` handling) before invoking a tool; the CLI/
# library path (agent.py's iter_agent_steps) never sets it, so it stays
# at DEFAULT_NAMESPACE there, which is the same single-shared-bucket
# behavior this had before namespacing existed -- unchanged for anyone
# not going through the web API. See memory.py's module docstring
# (design choice 4) for what this partitioning does and doesn't
# guarantee: it stops accidental cross-tenant reads between callers that
# each honestly report their own namespace, but nothing here verifies
# that a namespace claim is genuine -- that has to come from a trusted
# auth layer, which this project does not implement.
_memory_namespace: ContextVar[str] = ContextVar(
    "memory_namespace", default=memory_module.DEFAULT_NAMESPACE
)


@contextmanager
def memory_namespace_scope(namespace: str) -> Iterator[None]:
    """Scopes every `recall`/`remember` tool call made inside this
    `with` block to `namespace`, restoring the previous value on exit
    (including if the block raises). `web/app.py` wraps each request's
    tool dispatch in this, keyed off its `X-Memory-Namespace` header
    (default namespace if the header is absent), so one request's
    memory scope can never leak into another's -- important because a
    single ContextVar set-and-forget (no reset) would otherwise leave
    whatever namespace the last request set in place for the next one
    that forgets to set it.
    """
    token = _memory_namespace.set(namespace)
    try:
        yield
    finally:
        _memory_namespace.reset(token)


def remember(fact: str) -> str:
    """Tool wrapper around memory.remember(), bound to
    DEFAULT_MEMORY_STORE and the current `_memory_namespace`. Returns a
    short confirmation string (the Observation the agent loop /
    invoke-tool endpoint sees), rather than None, since every other
    tool in this module returns content the model can read back.
    """
    memory_module.remember(DEFAULT_MEMORY_STORE, fact, namespace=_memory_namespace.get())
    return f"Remembered: {fact}"


def recall(query: str) -> str:
    """Tool wrapper around memory.recall(), bound to
    DEFAULT_MEMORY_STORE and the current `_memory_namespace`. Joins the
    matched facts into one string (tool results are strings, not
    lists, everywhere else in this module) and is explicit when
    nothing matched rather than returning an empty string, matching
    search()'s "no fabricated answer" convention.
    """
    facts = memory_module.recall(DEFAULT_MEMORY_STORE, query, namespace=_memory_namespace.get())
    if not facts:
        return "No relevant memories found."
    return "\n".join(f"- {fact}" for fact in facts)


TOOLS: Dict[str, Callable[[str], object]] = {
    "search": search,
    "calculator": calculator,
    "recall": recall,
    "remember": remember,
}

# Pydantic model each tool validates its raw Action Input string
# against. Exported mainly so callers building on this package (a UI,
# a docs generator, an eval harness) can introspect a tool's accepted
# shape without importing the tool function's internals.
TOOL_SCHEMAS: Dict[str, Type[BaseModel]] = {
    "search": SearchInput,
    "calculator": CalculatorInput,
    "recall": memory_module.RecallInput,
    "remember": memory_module.RememberInput,
}
