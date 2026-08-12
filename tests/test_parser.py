import re

from react_agent.parser import parse_step


def test_parses_action_and_input():
    text = (
        "Thought: I should search for this.\n"
        "Action: search\n"
        "Action Input: capital of France"
    )
    step = parse_step(text)
    assert step.is_action
    assert not step.is_final
    assert step.action == "search"
    assert step.action_input == "capital of France"


def test_parses_final_answer():
    text = "Thought: I now know the answer.\nFinal Answer: 42"
    step = parse_step(text)
    assert step.is_final
    assert step.final_answer == "42"


def test_final_answer_takes_priority_over_action():
    # A model that hedges and emits both should be treated as done.
    text = (
        "Thought: done.\n"
        "Action: calculator\n"
        "Action Input: 1+1\n"
        "Final Answer: 2"
    )
    step = parse_step(text)
    assert step.is_final
    assert step.final_answer == "2"


def test_malformed_output_returns_empty_step():
    text = "Thought: I'm thinking about it but not sure what to do."
    step = parse_step(text)
    assert not step.is_action
    assert not step.is_final


def test_does_not_false_positive_on_action_word_in_prose():
    # Regression test for the original unanchored regex, which matched
    # `re.search(r"Action:\s*(.*)", answer)` anywhere in the string -
    # including inside a Thought that merely mentions "Action:" and
    # "Action Input:" without actually deciding to call a tool.
    #
    # Deliberately has NO "Final Answer:" line: parse_step checks that
    # pattern first and returns immediately on a match, so a test text
    # containing one would never even reach the Action-parsing branch,
    # making the test pass regardless of whether the anchoring fix is
    # present. (An earlier version of this test had exactly that bug -
    # verified by reverting to the old unanchored regex and confirming
    # it still passed.)
    text = (
        "Thought: I recall the format is Action: <tool name>, "
        "Action Input: <value>, but I have not decided what to do yet."
    )
    step = parse_step(text)
    assert not step.is_action
    assert not step.is_final


def test_old_unanchored_pattern_would_have_false_positived():
    # Companion test: proves the text above is a genuine regression case
    # by showing the pre-fix pattern really would misparse it as a tool
    # call, so the assertion above is actually meaningful and not just
    # a text that happens not to match anything.
    old_action_re = re.compile(r"Action:\s*(.*)")
    old_input_re = re.compile(r"Action Input:\s*(.*)")
    text = (
        "Thought: I recall the format is Action: <tool name>, "
        "Action Input: <value>, but I have not decided what to do yet."
    )
    assert old_action_re.search(text) and old_input_re.search(text)


def test_multiline_final_answer():
    text = "Thought: wrapping up.\nFinal Answer: line one\nline two"
    step = parse_step(text)
    assert step.is_final
    assert "line one" in step.final_answer
    assert "line two" in step.final_answer


# --- <think> block handling (reasoning models, e.g. DeepSeek-R1) ---------

def test_strips_think_block_and_still_parses_final_answer():
    text = (
        "<think>Let me consider the arithmetic here step by step.</think>\n"
        "Thought: I now know the answer.\n"
        "Final Answer: 42"
    )
    step = parse_step(text)
    assert step.is_final
    assert step.final_answer == "42"
    assert step.reasoning == "Let me consider the arithmetic here step by step."


def test_strips_think_block_and_still_parses_action():
    text = (
        "<think>I should probably use the calculator tool here.</think>\n"
        "Thought: computing.\n"
        "Action: calculator\n"
        "Action Input: 2 + 2"
    )
    step = parse_step(text)
    assert step.is_action
    assert step.action == "calculator"
    assert step.action_input == "2 + 2"
    assert step.reasoning == "I should probably use the calculator tool here."


def test_think_block_mentioning_final_answer_is_not_misparsed():
    # Regression case this feature exists for: a reasoning block that
    # muses about the output format, including the literal words
    # "Final Answer:", must not be mistaken for the model's actual
    # decision -- only the text after </think> should be parsed.
    text = (
        "<think>I recall the format ends with something like "
        "Final Answer: <answer>, but I haven't decided yet.</think>\n"
        "Thought: still working on it.\n"
        "Action: calculator\n"
        "Action Input: 3 * 3"
    )
    step = parse_step(text)
    assert step.is_action
    assert not step.is_final
    assert step.action == "calculator"


def test_no_think_block_leaves_reasoning_none():
    text = "Thought: straightforward.\nFinal Answer: done"
    step = parse_step(text)
    assert step.reasoning is None


def test_multiline_think_block_captured_fully():
    text = (
        "<think>\nFirst I consider A.\nThen I consider B.\n</think>\n"
        "Thought: done.\nFinal Answer: ok"
    )
    step = parse_step(text)
    assert "First I consider A." in step.reasoning
    assert "Then I consider B." in step.reasoning
