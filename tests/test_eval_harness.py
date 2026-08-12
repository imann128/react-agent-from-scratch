"""Tests for eval/eval_agent.py.

These do NOT test whether a real LLM passes the benchmark cases -- that
requires a real provider and network access, and is explicitly outside
what this harness's own correctness tests should depend on (see
eval_agent.py's module docstring). What's tested here is the harness
machinery itself: that run_case counts turns and status correctly
against a scripted LLM, and that each case's `check` predicate actually
discriminates a correct answer from a wrong one (a check that returns
True unconditionally would make the whole harness meaningless and this
wouldn't catch it any other way).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "eval"))

from eval_agent import CASES, make_fake_llm_for, run_case, run_suite


def make_scripted_llm(responses):
    responses = iter(responses)

    def call(messages):
        return next(responses)

    return call


class TestRunCase:
    def test_passing_case_reports_passed_and_final_status(self):
        case = CASES[0]  # simple_arithmetic: "128 * 45 + 320"
        llm = make_scripted_llm([
            "Thought: compute it.\nAction: calculator\nAction Input: 128 * 45 + 320",
            "Thought: done.\nFinal Answer: 6080",
        ])
        result = run_case(case, llm)
        assert result["passed"] is True
        assert result["status"] == "final"
        assert result["turns"] == 2
        assert result["elapsed_s"] >= 0

    def test_wrong_answer_reports_failed_not_crashed(self):
        case = CASES[0]
        llm = make_scripted_llm([
            "Thought: done.\nFinal Answer: 999999",
        ])
        result = run_case(case, llm)
        assert result["passed"] is False
        assert result["status"] == "final"

    def test_max_steps_exhaustion_reports_failed_with_max_steps_status(self):
        case = CASES[0]
        llm = make_scripted_llm(["Thought: still thinking..."] * 10)
        result = run_case(case, llm)
        assert result["passed"] is False
        assert result["status"] == "max_steps"
        assert result["turns"] == case.max_turns


class TestFakeMode:
    def test_fake_llm_answers_directly_with_no_tool_use(self):
        case = CASES[0]
        llm = make_fake_llm_for(case)
        result = run_case(case, llm)
        assert result["passed"] is True
        assert result["turns"] == 1  # answers on the very first call, no Action

    def test_fake_llm_raises_if_called_a_second_time(self):
        # Guards the harness itself: if iter_agent_steps ever called the
        # LLM again after a Final Answer (a real bug elsewhere), this
        # would surface it loudly instead of silently returning garbage.
        import pytest

        case = CASES[0]
        llm = make_fake_llm_for(case)
        llm([{"role": "user", "content": "x"}])
        with pytest.raises(AssertionError):
            llm([{"role": "user", "content": "x"}])

    def test_run_suite_fake_all_cases_pass(self):
        # Smoke test: the harness's own plumbing runs end-to-end over
        # every case with zero network access. Doesn't validate model
        # quality (see module docstring) -- validates the harness code.
        results = run_suite("fake")
        assert len(results) == len(CASES)
        assert all(r["passed"] for r in results)


class TestCaseChecksAreDiscriminating:
    # The whole harness is only meaningful if each case's `check` can
    # actually fail -- a predicate that's accidentally `lambda a: True`
    # would make every real-provider run report 100% regardless of
    # model quality. Verify each check rejects an obviously-wrong answer
    # in addition to accepting its own fake_answer (accepting the real
    # fake_answer is already covered by test_run_suite_fake_all_cases_pass).
    def test_every_case_check_rejects_an_unrelated_answer(self):
        garbage = "I like turtles."
        for case in CASES:
            assert not case.check(garbage), (
                f"{case.name}'s check() accepted an unrelated answer "
                f"({garbage!r}) -- it isn't discriminating anything."
            )

    def test_every_case_fake_answer_actually_satisfies_its_own_check(self):
        # Regression guard for a copy-paste mistake between a case's
        # `check` and its `fake_answer` -- if they drift, --provider
        # fake would start failing even though nothing is actually
        # wrong with the agent.
        for case in CASES:
            assert case.check(case.fake_answer), (
                f"{case.name}'s fake_answer ({case.fake_answer!r}) does "
                "not satisfy its own check -- they've drifted apart."
            )
