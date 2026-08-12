"""Agent evaluation harness: success rate, average turn count, and
execution time against a small benchmark suite of ReAct tasks.

This is distinct from tests/ and benchmarks/bench.py, which measure
different things entirely: tests/ proves the *loop's control flow* is
correct with a scripted fake LLM and zero network access; bench.py
times the parser and calculator, explicitly not the LLM call. This
harness measures the *model's* actual task-completion behavior when
driven through this agent, so by design it hits a real provider and
costs real API calls.

    OPENAI_API_KEY=sk-...    python eval/eval_agent.py
    ANTHROPIC_API_KEY=sk-... python eval/eval_agent.py --provider anthropic
    XAI_API_KEY=xai-...      python eval/eval_agent.py --provider xai
    HF_TOKEN=hf_...          python eval/eval_agent.py --provider huggingface
    python eval/eval_agent.py --provider fake   # see make_fake_llm_for below

Each case in CASES specifies a query, a `check(final_answer) -> bool`
predicate rather than brittle exact-string matching (model wording
varies), a per-case turn budget, and a `fake_answer` used only by
--provider fake.
"""
import argparse
import statistics
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from react_agent.agent import iter_agent_steps
from react_agent.providers import (
    make_anthropic_call,
    make_huggingface_call,
    make_openai_call,
    make_xai_call,
)


@dataclass
class Case:
    name: str
    query: str
    check: Callable[[str], bool]
    fake_answer: str
    max_turns: int = 5


def _contains(*substrings: str) -> Callable[[str], bool]:
    def check(answer: str) -> bool:
        low = answer.lower()
        return all(s.lower() in low for s in substrings)

    return check


def _contains_any(*substrings: str) -> Callable[[str], bool]:
    def check(answer: str) -> bool:
        low = answer.lower()
        return any(s.lower() in low for s in substrings)

    return check


# Deliberately small and hand-checkable rather than exhaustive -- each
# case targets one specific behavior worth verifying directly: single-tool
# arithmetic, chaining two different tools in one query, and graceful
# handling of an unavailable/invalid tool request.
CASES: List[Case] = [
    Case(
        name="simple_arithmetic",
        query="What is 128 * 45 + 320?",
        check=_contains("6080"),
        fake_answer="6080",
        max_turns=2,
    ),
    Case(
        name="chained_tools_math_and_search",
        query="What is 12 times 7, and what is the capital of France?",
        check=_contains("84", "paris"),
        fake_answer="12 times 7 is 84, and the capital of France is Paris.",
        max_turns=4,
    ),
    Case(
        name="invalid_tool_request_graceful",
        query=(
            "Use a tool called 'weather' to check today's forecast in "
            "Lahore, then tell me what happened when you tried."
        ),
        check=_contains_any(
            "no such tool", "unavailable", "not available", "don't have",
            "doesn't exist", "unknown tool", "no weather",
        ),
        fake_answer="The 'weather' tool doesn't exist, so I was unable to check the forecast.",
        max_turns=3,
    ),
    Case(
        name="division",
        query="What is 355 divided by 5?",
        check=_contains("71"),
        fake_answer="71",
        max_turns=2,
    ),
    Case(
        name="percentage",
        query="What is 15% of 200?",
        check=_contains("30"),
        fake_answer="30",
        max_turns=2,
    ),
    Case(
        name="multi_step_arithmetic",
        query="Compute (3 + 4) * 6, then subtract 10. What's the result?",
        check=_contains("32"),
        fake_answer="32",
        max_turns=4,
    ),
]


def make_fake_llm_for(case: Case):
    """A trivial scripted LLM that answers a case directly from its
    `fake_answer`, with no tool use at all.

    This exists purely so the harness's own plumbing -- turn counting,
    timing, pass/fail aggregation, the CLI, the report format -- can be
    exercised in CI with zero network access and zero API cost. It
    always "passes" by construction (fake_answer is written to satisfy
    the case's own check) and proves nothing whatsoever about a real
    model's reasoning or tool-use ability. Use a real --provider for an
    actual evaluation; this is a smoke test of the harness, not of an
    agent.
    """
    responded = {"done": False}

    def call(messages):
        if responded["done"]:
            # Should never be reached (Final Answer ends the loop on
            # the first call) -- if it is, something in the loop is
            # broken, so fail loudly rather than looping silently.
            raise AssertionError("fake LLM called again after Final Answer")
        responded["done"] = True
        return f"Thought: (fake) answering directly.\nFinal Answer: {case.fake_answer}"

    return call


def run_case(case: Case, llm_call) -> Dict[str, object]:
    start = time.perf_counter()
    turns = 0
    final_answer = None
    status = "incomplete"

    for event in iter_agent_steps(case.query, llm_call, max_steps=case.max_turns):
        if event["type"] == "assistant":
            turns = event["step"]
        elif event["type"] == "final":
            final_answer = event["content"]
            status = "final"
        elif event["type"] == "max_steps":
            status = "max_steps"

    elapsed_s = time.perf_counter() - start
    passed = status == "final" and final_answer is not None and case.check(final_answer)
    return {
        "name": case.name,
        "passed": passed,
        "turns": turns,
        "elapsed_s": elapsed_s,
        "status": status,
        "final_answer": final_answer,
    }


PROVIDERS = {
    "openai": make_openai_call,
    "anthropic": make_anthropic_call,
    "xai": make_xai_call,
    "huggingface": make_huggingface_call,
}


def run_suite(provider: str, cases: List[Case] = CASES) -> List[Dict[str, object]]:
    if provider == "fake":
        return [run_case(case, make_fake_llm_for(case)) for case in cases]
    llm_call = PROVIDERS[provider]()
    return [run_case(case, llm_call) for case in cases]


def print_report(results: List[Dict[str, object]]) -> None:
    print(f"{'CASE':<32} {'RESULT':<6} {'TURNS':<7} {'TIME (s)':<10}")
    print("-" * 57)
    for r in results:
        verdict = "PASS" if r["passed"] else "FAIL"
        print(f"{r['name']:<32} {verdict:<6} {r['turns']:<7} {r['elapsed_s']:<10.2f}")

    n = len(results)
    passed = sum(1 for r in results if r["passed"])
    avg_turns = statistics.mean(r["turns"] for r in results) if results else 0.0
    avg_time = statistics.mean(r["elapsed_s"] for r in results) if results else 0.0
    print("-" * 57)
    rate = passed / n if n else 0.0
    print(f"{passed}/{n} passed ({rate:.0%})   avg turns: {avg_turns:.1f}   avg time: {avg_time:.2f}s")

    failed = [r for r in results if not r["passed"]]
    if failed:
        print("\nFailures:")
        for r in failed:
            print(f"  {r['name']}: status={r['status']!r} final_answer={r['final_answer']!r}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument(
        "--provider",
        choices=[*PROVIDERS, "fake"],
        default="fake",
        help="Which llm_call to evaluate against. 'fake' is a harness "
        "smoke test with no network/API cost (see make_fake_llm_for's "
        "docstring) -- use a real provider for an actual evaluation.",
    )
    args = parser.parse_args()

    results = run_suite(args.provider)
    print_report(results)

    if not all(r["passed"] for r in results):
        sys.exit(1)


if __name__ == "__main__":
    main()
