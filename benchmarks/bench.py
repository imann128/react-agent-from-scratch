"""Local throughput benchmark for the parser and calculator.

Deliberately does NOT benchmark the LLM call or the search tool --
those numbers are dominated by network/provider latency and would just
be measuring someone else's API, not this codebase. This measures the
parts that are actually this project's code.

    python benchmarks/bench.py
"""
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from react_agent.parser import parse_step
from react_agent.tools import calculator

N = 50_000

ACTION_TEXT = (
    "Thought: I should look this up.\n"
    "Action: search\n"
    "Action Input: capital of France"
)
FINAL_TEXT = "Thought: I now know the answer.\nFinal Answer: Paris is the capital of France."
CALC_EXPR = "(2 + 3.5 * 4 - 1) / 2 ** 3 % 5"


def bench(fn, *args, n=N):
    # Warm up (import caches, etc.) before timing.
    for _ in range(1000):
        fn(*args)
    start = time.perf_counter()
    for _ in range(n):
        fn(*args)
    elapsed = time.perf_counter() - start
    return n / elapsed, elapsed


def main():
    print(f"Benchmarking {N:,} iterations each on Python {sys.version.split()[0]}\n")

    rate, elapsed = bench(parse_step, ACTION_TEXT)
    print(f"parse_step (action text): {rate:,.0f} calls/sec  ({elapsed*1000:.1f} ms total)")

    rate, elapsed = bench(parse_step, FINAL_TEXT)
    print(f"parse_step (final text):  {rate:,.0f} calls/sec  ({elapsed*1000:.1f} ms total)")

    rate, elapsed = bench(calculator, CALC_EXPR)
    print(f"calculator:                {rate:,.0f} calls/sec  ({elapsed*1000:.1f} ms total)")


if __name__ == "__main__":
    main()
