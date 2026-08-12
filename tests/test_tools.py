import pytest
import requests

from react_agent.tools import calculator, search


class TestCalculator:
    def test_basic_arithmetic(self):
        assert calculator("2 + 2") == 4
        assert calculator("2 + 2 * 3") == 8
        assert calculator("(1 + 2) * 3") == 9
        assert calculator("10 / 4") == 2.5
        assert calculator("2 ** 10") == 1024
        assert calculator("-5 + 3") == -2
        assert calculator("7 % 3") == 1

    def test_caret_is_accepted_as_exponentiation(self):
        # '^' is bitwise XOR in real Python, not power -- but this is a
        # calculator tool, and everyday/calculator notation uses '^' for
        # "to the power of". calculator() translates '^' to '**' before
        # parsing, so '2^4' means 2**4 (16), never real XOR (which would
        # silently give 6 -- a wrong answer with no error, the worst
        # possible outcome for a calculator).
        assert calculator("2^4") == 16
        assert calculator("2^10") == calculator("2 ** 10")
        assert calculator("2^-1") == 0.5  # unary minus still works after translation

    def test_caret_still_bounded_like_pow(self):
        # The '^' -> '**' translation happens before _eval_node runs, so
        # the same exponent/magnitude bounds that protect '**' apply
        # identically to '^' -- this isn't a separate, unguarded path.
        with pytest.raises(ValueError):
            calculator("9^9^9")

    def test_rejects_code_injection(self):
        # This is exactly the kind of payload that escapes a
        # `eval(expr, {"__builtins__": {}}, {})` sandbox via attribute
        # chains on builtin objects. The AST whitelist rejects it
        # because Call/Attribute nodes aren't in the allowed grammar.
        with pytest.raises(ValueError):
            calculator("().__class__.__base__.__subclasses__()")

    def test_rejects_name_lookup(self):
        with pytest.raises(ValueError):
            calculator("__import__('os').system('echo pwned')")

    def test_rejects_garbage_input(self):
        with pytest.raises(ValueError):
            calculator("not an expression")

    def test_division_by_zero_raises(self):
        # Deliberately NOT caught here - agent.py is responsible for
        # turning tool exceptions into Observations, so the tool itself
        # should just raise naturally.
        with pytest.raises(ZeroDivisionError):
            calculator("1 / 0")

    def test_rejects_bool_literals(self):
        # bool is a subclass of int, and Python constant-folds True/False
        # into ast.Constant nodes - so a naive `isinstance(value, (int,
        # float))` check accepts them as numbers. calculator's own
        # docstring promises numbers and arithmetic only, so True/False
        # must be rejected like any other non-numeric token.
        with pytest.raises(ValueError):
            calculator("True")
        with pytest.raises(ValueError):
            calculator("True + 1")
        with pytest.raises(ValueError):
            calculator("False")

    def test_rejects_oversized_exponent(self):
        # A single "**" with a huge exponent (e.g. from a right-
        # associative chain like 9**9**9 = 9**387420489) tries to
        # materialize a number with hundreds of millions of digits -
        # a hang/memory-exhaustion DoS, not a crash the AST whitelist
        # alone prevents (Pow is a legitimately whitelisted operator).
        with pytest.raises(ValueError):
            calculator("9 ** 9 ** 9")
        with pytest.raises(ValueError):
            calculator("2 ** 100000")

    def test_allows_reasonably_large_exponents(self):
        # The bound must not be so tight it breaks legitimate arithmetic.
        assert calculator("2 ** 10") == 1024
        assert calculator("2 ** 100") == 2**100

    def test_rejects_compounding_exponent_chain(self):
        # Each individual "**" here has a small, in-bounds exponent, but
        # chaining them compounds the digit count multiplicatively. The
        # post-operation magnitude check (not just the per-exponent one)
        # is what has to catch this.
        with pytest.raises(ValueError):
            calculator("((10 ** 900) ** 900) ** 900")

    def test_fractional_and_negative_exponents_still_work(self):
        # Regression guard: the exponent bound compares abs(exponent),
        # so it must not accidentally break non-integer or negative
        # exponents, which are legitimate and small in magnitude.
        assert calculator("2 ** 0.5") == 2**0.5
        assert calculator("2 ** -1") == 0.5

    def test_rejects_empty_expression_via_validation(self):
        # Enforced by CalculatorInput's min_length=1 now, before the
        # string even reaches ast.parse.
        with pytest.raises(ValueError):
            calculator("")

    def test_rejects_oversized_expression_string_via_validation(self):
        # A very long expression string is rejected by CalculatorInput's
        # max_length before any AST work happens -- distinct from (and a
        # cheaper first line of defense than) the exponent/magnitude
        # bounds on the *evaluated* result.
        with pytest.raises(ValueError):
            calculator("1+1" * 1000)


class TestSearch:
    # search() branches on TAVILY_API_KEY at call time (see its
    # docstring). Every DDG-path test below must run as though that key
    # is absent, regardless of what's actually set in the shell running
    # pytest -- otherwise these tests would flip to the Tavily path (and
    # fail, since they only monkeypatch requests.get, not requests.post)
    # on any machine/CI runner that happens to have a real key exported.
    @pytest.fixture(autouse=True)
    def _no_tavily_key(self, monkeypatch):
        monkeypatch.delenv("TAVILY_API_KEY", raising=False)

    def test_returns_abstract_when_present(self, monkeypatch):
        class FakeResponse:
            def raise_for_status(self):
                pass

            def json(self):
                return {"AbstractText": "Paris is the capital of France.", "RelatedTopics": []}

        monkeypatch.setattr(requests, "get", lambda *a, **k: FakeResponse())
        assert search("capital of France") == "Paris is the capital of France."

    def test_falls_back_to_related_topic(self, monkeypatch):
        class FakeResponse:
            def raise_for_status(self):
                pass

            def json(self):
                return {
                    "AbstractText": "",
                    "RelatedTopics": [{"Text": "A related fact."}],
                }

        monkeypatch.setattr(requests, "get", lambda *a, **k: FakeResponse())
        assert search("something obscure") == "A related fact."

    def test_no_result_is_explicit_not_fabricated(self, monkeypatch):
        class FakeResponse:
            def raise_for_status(self):
                pass

            def json(self):
                return {"AbstractText": "", "RelatedTopics": []}

        monkeypatch.setattr(requests, "get", lambda *a, **k: FakeResponse())
        result = search("xyzzy nonsense query")
        assert "No instant answer found" in result

    def test_network_failure_returns_error_string_not_exception(self, monkeypatch):
        def raise_error(*a, **k):
            raise requests.RequestException("timeout")

        monkeypatch.setattr(requests, "get", raise_error)
        result = search("anything")
        assert "Search failed" in result

    def test_oversized_abstract_is_truncated(self, monkeypatch):
        from react_agent.tools import _MAX_RESULT_CHARS

        class FakeResponse:
            def raise_for_status(self):
                pass

            def json(self):
                return {"AbstractText": "x" * (_MAX_RESULT_CHARS * 2), "RelatedTopics": []}

        monkeypatch.setattr(requests, "get", lambda *a, **k: FakeResponse())
        result = search("something huge")
        assert len(result) < _MAX_RESULT_CHARS * 2
        assert "truncated" in result


class TestSearchViaTavily:
    # With TAVILY_API_KEY set, search() must go through requests.post to
    # Tavily's endpoint, not requests.get to DDG -- these tests
    # monkeypatch requests.post accordingly, and would fail loudly if
    # search() somehow fell through to the DDG path instead.
    @pytest.fixture(autouse=True)
    def _tavily_key(self, monkeypatch):
        monkeypatch.setenv("TAVILY_API_KEY", "tvly-test-key")

    def test_returns_synthesized_answer_when_present(self, monkeypatch):
        class FakeResponse:
            def raise_for_status(self):
                pass

            def json(self):
                return {"answer": "Paris is the capital of France.", "results": []}

        captured = {}

        def fake_post(url, headers=None, json=None, timeout=None):
            captured["url"] = url
            captured["headers"] = headers
            captured["json"] = json
            return FakeResponse()

        monkeypatch.setattr(requests, "post", fake_post)
        assert search("capital of France") == "Paris is the capital of France."
        # The key must travel as a Bearer token, never in the URL/query
        # string (see _search_via_tavily's docstring) -- a query-param
        # key would leak into server logs and browser/proxy history.
        assert captured["url"] == "https://api.tavily.com/search"
        assert captured["headers"]["Authorization"] == "Bearer tvly-test-key"
        assert "tvly-test-key" not in captured["url"]

    def test_falls_back_to_first_result_when_no_answer(self, monkeypatch):
        class FakeResponse:
            def raise_for_status(self):
                pass

            def json(self):
                return {
                    "answer": "",
                    "results": [{"title": "Some Page", "content": "Relevant snippet.", "url": "https://example.com"}],
                }

        monkeypatch.setattr(requests, "post", lambda *a, **k: FakeResponse())
        result = search("something obscure")
        assert "Relevant snippet." in result
        assert "Some Page" in result

    def test_no_result_is_explicit_not_fabricated(self, monkeypatch):
        class FakeResponse:
            def raise_for_status(self):
                pass

            def json(self):
                return {"answer": "", "results": []}

        monkeypatch.setattr(requests, "post", lambda *a, **k: FakeResponse())
        result = search("xyzzy nonsense query")
        assert "No result found" in result

    def test_network_failure_returns_error_string_not_exception(self, monkeypatch):
        def raise_error(*a, **k):
            raise requests.RequestException("timeout")

        monkeypatch.setattr(requests, "post", raise_error)
        result = search("anything")
        assert "Search failed" in result

    def test_oversized_answer_is_truncated(self, monkeypatch):
        from react_agent.tools import _MAX_RESULT_CHARS

        class FakeResponse:
            def raise_for_status(self):
                pass

            def json(self):
                return {"answer": "x" * (_MAX_RESULT_CHARS * 2), "results": []}

        monkeypatch.setattr(requests, "post", lambda *a, **k: FakeResponse())
        result = search("something huge")
        assert len(result) < _MAX_RESULT_CHARS * 2
        assert "truncated" in result

    def test_does_not_call_ddg_when_key_is_set(self, monkeypatch):
        # Regression guard for the branch itself: if this ever silently
        # called both, or fell through to DDG, this monkeypatch (which
        # deliberately breaks requests.get) would make that obvious via
        # a raised exception failing the test, rather than the bug
        # slipping by unnoticed.
        def get_should_not_be_called(*a, **k):
            raise AssertionError("requests.get was called; search() should have used Tavily")

        monkeypatch.setattr(requests, "get", get_should_not_be_called)
        monkeypatch.setattr(
            requests,
            "post",
            lambda *a, **k: type("R", (), {"raise_for_status": lambda self: None, "json": lambda self: {"answer": "ok", "results": []}})(),
        )
        assert search("anything") == "ok"

    def test_rejects_empty_query_via_validation(self):
        with pytest.raises(ValueError):
            search("")

    def test_rejects_oversized_query_via_validation(self):
        with pytest.raises(ValueError):
            search("x" * 5000)


class TestMemoryToolNamespaceScope:
    # tools.py's recall()/remember() read the namespace to use from a
    # ContextVar (see memory_namespace_scope), not a function argument,
    # since TOOLS values are called through the single-arg
    # Callable[[str], object] contract every tool shares. These tests
    # exercise that ContextVar plumbing directly, distinct from
    # memory.py's own namespace tests (test_memory.py) which cover the
    # underlying storage/retrieval partitioning.
    def test_calls_outside_any_scope_use_the_default_namespace(self, tmp_path, monkeypatch):
        import react_agent.tools as tools_module

        monkeypatch.setattr(tools_module, "DEFAULT_MEMORY_STORE", str(tmp_path / "mem.db"))
        tools_module.TOOLS["remember"]("a fact with no explicit namespace")
        result = tools_module.TOOLS["recall"]("fact with no explicit namespace")
        assert "a fact with no explicit namespace" in result

    def test_memory_namespace_scope_isolates_recall_between_namespaces(self, tmp_path, monkeypatch):
        import react_agent.tools as tools_module
        from react_agent.tools import memory_namespace_scope

        monkeypatch.setattr(tools_module, "DEFAULT_MEMORY_STORE", str(tmp_path / "mem.db"))

        with memory_namespace_scope("alice"):
            tools_module.TOOLS["remember"]("alice likes tea")
        with memory_namespace_scope("bob"):
            tools_module.TOOLS["remember"]("bob likes coffee")
            bob_view = tools_module.TOOLS["recall"]("what does bob like")

        with memory_namespace_scope("alice"):
            alice_view = tools_module.TOOLS["recall"]("what does alice like")

        assert "bob likes coffee" in bob_view
        assert "alice likes tea" not in bob_view
        assert "alice likes tea" in alice_view
        assert "bob likes coffee" not in alice_view

    def test_memory_namespace_scope_restores_previous_value_on_exit(self, tmp_path, monkeypatch):
        import react_agent.tools as tools_module
        from react_agent.tools import memory_namespace_scope

        monkeypatch.setattr(tools_module, "DEFAULT_MEMORY_STORE", str(tmp_path / "mem.db"))

        with memory_namespace_scope("outer"):
            assert tools_module._memory_namespace.get() == "outer"
            with memory_namespace_scope("inner"):
                assert tools_module._memory_namespace.get() == "inner"
            assert tools_module._memory_namespace.get() == "outer"
        assert tools_module._memory_namespace.get() == tools_module.memory_module.DEFAULT_NAMESPACE

    def test_memory_namespace_scope_restores_on_exception(self, tmp_path, monkeypatch):
        import react_agent.tools as tools_module
        from react_agent.tools import memory_namespace_scope

        monkeypatch.setattr(tools_module, "DEFAULT_MEMORY_STORE", str(tmp_path / "mem.db"))
        default = tools_module._memory_namespace.get()

        with pytest.raises(RuntimeError):
            with memory_namespace_scope("temporary"):
                raise RuntimeError("boom")

        assert tools_module._memory_namespace.get() == default


class TestToolSchemas:
    def test_tool_schemas_exposes_all_four_tools(self):
        from react_agent.tools import TOOL_SCHEMAS

        # Kept in sync with TOOLS in tools.py and with web/app.py's
        # /tools endpoint (see TestHealthAndTools in test_web_app.py) --
        # recall/remember are wired through tools.py's memory wrappers,
        # not just present in memory.py.
        assert set(TOOL_SCHEMAS) == {"calculator", "search", "recall", "remember"}

    def test_calculator_schema_validates_expression_field(self):
        from react_agent.tools import CalculatorInput

        assert CalculatorInput(expression="1 + 1").expression == "1 + 1"
        with pytest.raises(Exception):
            CalculatorInput(expression="")

    def test_search_schema_validates_query_field(self):
        from react_agent.tools import SearchInput

        assert SearchInput(query="hello").query == "hello"
        with pytest.raises(Exception):
            SearchInput(query="")
