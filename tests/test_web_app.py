"""Tests for web/app.py -- the HTTP layer over start_agent()/advance()/
RunStore. Every test builds its own app via create_app(store=...,
llm_call=...), same dependency-injection pattern as make_fake_llm
elsewhere in this suite: a RunStore over a tmp_path sqlite file (never
the real on-disk default) and a scripted llm_call (never a real
provider, never network).
"""
import pytest
from fastapi.testclient import TestClient

from react_agent.store import RunStore
from web.app import create_app


def make_fake_llm(responses):
    responses = iter(responses)

    def call(messages):
        return next(responses)

    return call


def make_client(tmp_path, responses, db_name="runs.db", **app_kwargs):
    store = RunStore(str(tmp_path / db_name))
    app = create_app(store=store, llm_call=make_fake_llm(responses), **app_kwargs)
    return TestClient(app)


def make_erroring_client(tmp_path, exc, db_name="runs.db", **app_kwargs):
    """Like make_client, but the fake llm_call always raises `exc` --
    for exercising the retries-exhausted / llm_error(-turned-502) path.

    create_app() no longer takes llm_retry_backoff/llm_max_retries (those
    knobs were removed -- advance()'s hardcoded 2 retries / 0.5s backoff
    base apply everywhere now), so this can no longer disable the real
    backoff delay by passing a kwarg. Call no_backoff_sleep() (below) in
    the test itself to patch out the sleep instead.
    """
    store = RunStore(str(tmp_path / db_name))

    def call(messages):
        raise exc

    app = create_app(store=store, llm_call=call, **app_kwargs)
    return TestClient(app)


def no_backoff_sleep(monkeypatch):
    """Patches out state.py's time.sleep so tests that exhaust
    advance()'s retry budget (now a fixed 0.5s/1.0s backoff, since
    create_app() no longer exposes a way to shrink it) don't actually
    block for ~1.5s per test.
    """
    monkeypatch.setattr("react_agent.state.time.sleep", lambda seconds: None)


class TestHealthAndTools:
    def test_health(self, tmp_path):
        with make_client(tmp_path, []) as client:
            resp = client.get("/health")
            assert resp.status_code == 200
            body = resp.json()
            assert body["status"] == "ok"
            # Reflects REACT_AGENT_PROVIDER (default "fake") -- not
            # hardcoded, since a UI showing the wrong model name would
            # be a worse failure mode than showing none at all.
            assert body["provider"] == "fake"

    def test_list_tools_exposes_all_four_schemas(self, tmp_path):
        with make_client(tmp_path, []) as client:
            resp = client.get("/tools")
            assert resp.status_code == 200
            body = resp.json()
            assert set(body) == {"calculator", "search", "recall", "remember"}
            # Spot-check it's a real JSON Schema, not just a name echo.
            assert "properties" in body["calculator"]


class TestBundledUI:
    def test_root_serves_the_bundled_index_html(self, tmp_path):
        # GET / serves web/static/index.html so the bundled single-page
        # UI can call every other endpoint same-origin, with no CORS
        # configuration required for it to work locally.
        with make_client(tmp_path, []) as client:
            resp = client.get("/")
            assert resp.status_code == 200
            assert "text/html" in resp.headers["content-type"]
            assert "Pulse Console" in resp.text

    def test_root_is_not_gated_by_require_api_key(self, tmp_path):
        # The page itself is static markup with nothing sensitive in it
        # -- gating it would just break the UI for a browser that hasn't
        # been taught to send X-API-Key on its very first request.
        with make_client(tmp_path, [], api_key="secret123") as client:
            resp = client.get("/")
            assert resp.status_code == 200

    def test_root_404s_clearly_if_index_html_is_missing(self, tmp_path, monkeypatch):
        import web.app as app_module

        monkeypatch.setattr(app_module, "_INDEX_HTML_PATH", tmp_path / "missing" / "index.html")
        with make_client(tmp_path, []) as client:
            resp = client.get("/")
            assert resp.status_code == 404
            assert "index.html" in resp.json()["detail"]


class TestInvokeTool:
    def test_invoke_calculator_returns_computed_result(self, tmp_path):
        with make_client(tmp_path, []) as client:
            resp = client.post("/tools/calculator/invoke", json={"input": "6 * 7"})
            assert resp.status_code == 200
            assert resp.json() == {"result": "42"}

    def test_invoke_unknown_tool_is_404(self, tmp_path):
        with make_client(tmp_path, []) as client:
            resp = client.post("/tools/weather/invoke", json={"input": "Lahore"})
            assert resp.status_code == 404

    def test_invoke_invalid_input_is_400_not_500(self, tmp_path):
        with make_client(tmp_path, []) as client:
            resp = client.post("/tools/calculator/invoke", json={"input": "not math"})
            assert resp.status_code == 400

    def test_invoke_surfaces_uncaught_tool_exceptions_as_400(self, tmp_path):
        # calculator deliberately does NOT catch ZeroDivisionError
        # itself (that's agent.py's job inside a real run) -- this
        # endpoint has no agent loop around it, so it must catch it
        # itself rather than letting it become an unhandled 500.
        with make_client(tmp_path, []) as client:
            resp = client.post("/tools/calculator/invoke", json={"input": "1/0"})
            assert resp.status_code == 400

    def test_invoke_remember_then_recall_round_trips(self, tmp_path, monkeypatch):
        import react_agent.tools as tools_module

        monkeypatch.setattr(tools_module, "DEFAULT_MEMORY_STORE", str(tmp_path / "mem.db"))
        with make_client(tmp_path, []) as client:
            client.post("/tools/remember/invoke", json={"input": "the user prefers dark mode"})
            resp = client.post("/tools/recall/invoke", json={"input": "does the user like dark mode"})
            assert "dark mode" in resp.json()["result"]


def _omniscient_eval_llm(messages):
    """Answers every case in eval/eval_agent.py's CASES correctly on
    the first turn, with no tool calls -- lets these tests exercise
    POST /evals/run's own plumbing (aggregation, response shape,
    which provider it reports) without depending on eval_agent.py's
    exact prompts/turn budgets, which tests/test_eval_harness.py
    already covers directly.
    """
    query = messages[-1]["content"] if messages else ""
    if "128 * 45" in query:
        answer = "6080"
    elif "12 times 7" in query:
        answer = "12 times 7 is 84, and the capital of France is Paris."
    elif "weather" in query.lower():
        answer = "The 'weather' tool doesn't exist, so it's unavailable."
    elif "355 divided by 5" in query:
        answer = "71"
    elif "15% of 200" in query:
        answer = "30"
    elif "(3 + 4) * 6" in query:
        answer = "32"
    else:
        answer = "unrecognized case"
    return f"Thought: answering directly.\nFinal Answer: {answer}"


class TestEvalsEndpoint:
    def test_run_evals_reports_aggregate_and_per_case_results(self, tmp_path):
        store = RunStore(str(tmp_path / "runs.db"))
        app = create_app(store=store, llm_call=_omniscient_eval_llm, rate_limit=None)
        with TestClient(app) as client:
            resp = client.post("/evals/run")
        assert resp.status_code == 200
        body = resp.json()
        assert body["provider"] == "fake"  # REACT_AGENT_PROVIDER unset in this test env
        assert body["total"] == len(body["cases"]) > 0
        # Every case answerable on the first turn by the llm above --
        # a real regression here (a broken check() predicate, a broken
        # aggregation) should make this assertion fail, not silently pass.
        assert body["passed"] == body["total"]
        assert body["avg_turns"] >= 1
        assert body["avg_elapsed_s"] >= 0
        assert {"name", "passed", "turns", "elapsed_s", "status", "final_answer"} <= set(
            body["cases"][0]
        )

    def test_run_evals_with_the_default_fake_provider_reports_failures_honestly(self, tmp_path):
        # web/llm.py's _fake_llm_call always echoes the query back
        # instead of attempting a real answer -- every case's check()
        # predicate should correctly reject that, not be fooled into a
        # false pass. This is the exact behavior the module docstring's
        # POST /evals/run section documents as expected, not a bug.
        from web.llm import _fake_llm_call

        store = RunStore(str(tmp_path / "runs.db"))
        app = create_app(store=store, llm_call=_fake_llm_call, rate_limit=None)
        with TestClient(app) as client:
            resp = client.post("/evals/run")
        assert resp.status_code == 200
        body = resp.json()
        assert body["passed"] == 0
        assert body["total"] > 0

    def test_run_evals_requires_api_key_when_configured(self, tmp_path):
        with make_client(tmp_path, [], api_key="secret-123") as client:
            resp = client.post("/evals/run")
            assert resp.status_code == 401


class TestCreateAndAdvanceRuns:
    def test_create_run_that_finishes_immediately(self, tmp_path):
        with make_client(tmp_path, ["Thought: done.\nFinal Answer: 42"]) as client:
            resp = client.post("/runs", json={"query": "what is 6 * 7?"})
            assert resp.status_code == 201
            body = resp.json()
            assert body["status"] == "done"
            assert [e["type"] for e in body["events"]] == ["assistant", "final"]

    def test_create_run_then_advance_through_a_tool_call(self, tmp_path):
        script = [
            "Thought: compute it.\nAction: calculator\nAction Input: 6 * 7",
            "Thought: done.\nFinal Answer: 42",
        ]
        with make_client(tmp_path, script) as client:
            resp = client.post("/runs", json={"query": "what is 6 * 7?"})
            run_id = resp.json()["run_id"]
            assert resp.json()["status"] == "running"

            resp2 = client.post(f"/runs/{run_id}/advance", json={})
            assert resp2.status_code == 200
            assert resp2.json()["status"] == "done"
            assert resp2.json()["events"][-1]["content"] == "42"

    def test_get_run_returns_full_transcript(self, tmp_path):
        with make_client(tmp_path, ["Thought: done.\nFinal Answer: 42"]) as client:
            run_id = client.post("/runs", json={"query": "q"}).json()["run_id"]
            resp = client.get(f"/runs/{run_id}")
            assert resp.status_code == 200
            body = resp.json()
            assert body["status"] == "done"
            assert body["result"] == "42"
            assert body["messages"][1]["content"] == "q"

    def test_get_unknown_run_is_404(self, tmp_path):
        with make_client(tmp_path, []) as client:
            resp = client.get("/runs/does-not-exist")
            assert resp.status_code == 404

    def test_advance_unknown_run_is_404(self, tmp_path):
        with make_client(tmp_path, []) as client:
            resp = client.post("/runs/does-not-exist/advance", json={})
            assert resp.status_code == 404

    def test_advance_a_finished_run_is_409(self, tmp_path):
        with make_client(tmp_path, ["Thought: done.\nFinal Answer: 42"]) as client:
            run_id = client.post("/runs", json={"query": "q"}).json()["run_id"]
            resp = client.post(f"/runs/{run_id}/advance", json={})
            assert resp.status_code == 409

    def test_query_length_is_validated_before_touching_the_agent(self, tmp_path):
        with make_client(tmp_path, []) as client:
            resp = client.post("/runs", json={"query": ""})
            assert resp.status_code == 422


class TestApprovalFlow:
    def test_advance_while_awaiting_approval_without_a_decision_is_400(self, tmp_path):
        script = ["Thought: compute it.\nAction: calculator\nAction Input: 6 * 7"]
        with make_client(tmp_path, script) as client:
            resp = client.post(
                "/runs",
                json={"query": "q", "sensitive_tools": ["calculator"]},
            )
            assert resp.json()["status"] == "awaiting_approval"
            run_id = resp.json()["run_id"]

            resp2 = client.post(f"/runs/{run_id}/advance", json={})
            assert resp2.status_code == 400

    def test_approve_executes_the_tool_and_deny_cancels_it(self, tmp_path):
        script = [
            "Thought: compute it.\nAction: calculator\nAction Input: 6 * 7",
            "Thought: done.\nFinal Answer: 42",
        ]
        with make_client(tmp_path, script) as client:
            run_id = client.post(
                "/runs", json={"query": "q", "sensitive_tools": ["calculator"]}
            ).json()["run_id"]

            resp = client.post(f"/runs/{run_id}/advance", json={"approval": True})
            assert resp.json()["events"][0]["type"] == "observation"
            assert resp.json()["events"][0]["content"] == "42"

    def test_denied_approval_feeds_back_cancellation(self, tmp_path):
        script = [
            "Thought: compute it.\nAction: calculator\nAction Input: 1/0",
            "Thought: giving up.\nFinal Answer: could not compute",
        ]
        with make_client(tmp_path, script) as client:
            run_id = client.post(
                "/runs", json={"query": "q", "sensitive_tools": ["calculator"]}
            ).json()["run_id"]

            resp = client.post(f"/runs/{run_id}/advance", json={"approval": False})
            assert "not approved" in resp.json()["events"][0]["content"]


class TestListAndDelete:
    def test_list_runs_reflects_status(self, tmp_path):
        with make_client(tmp_path, ["Thought: done.\nFinal Answer: 1"]) as client:
            run_id = client.post("/runs", json={"query": "q"}).json()["run_id"]
            resp = client.get("/runs")
            assert resp.status_code == 200
            summaries = {r["run_id"]: r for r in resp.json()}
            assert summaries[run_id]["status"] == "done"
            assert summaries[run_id]["result"] == "1"
            assert summaries[run_id]["step"] == 1

    def test_list_runs_filters_by_status(self, tmp_path):
        script = ["Thought: compute it.\nAction: calculator\nAction Input: 6 * 7"]
        with make_client(tmp_path, script) as client:
            pending_id = client.post(
                "/runs", json={"query": "q", "sensitive_tools": ["calculator"]}
            ).json()["run_id"]

            resp = client.get("/runs", params={"status": "awaiting_approval"})
            run_ids = [r["run_id"] for r in resp.json()]
            assert run_ids == [pending_id]

    def test_delete_run_removes_it(self, tmp_path):
        with make_client(tmp_path, ["Thought: done.\nFinal Answer: 1"]) as client:
            run_id = client.post("/runs", json={"query": "q"}).json()["run_id"]
            resp = client.delete(f"/runs/{run_id}")
            assert resp.status_code == 204
            assert client.get(f"/runs/{run_id}").status_code == 404

    def test_delete_unknown_run_is_404(self, tmp_path):
        with make_client(tmp_path, []) as client:
            resp = client.delete("/runs/does-not-exist")
            assert resp.status_code == 404


class TestCrossProcessHandoffOverHTTP:
    """The actual claim behind all of this: two independent FastAPI
    apps -- separate RunStore objects, separate llm_call closures,
    standing in for two different worker processes behind a load
    balancer -- can carry one run to completion, because nothing about
    it lives in either process's memory between requests. Only the
    shared sqlite file does.
    """

    def test_run_started_on_one_app_resumes_on_another(self, tmp_path):
        db_path = str(tmp_path / "shared.db")
        script = [
            "Thought: compute it.\nAction: calculator\nAction Input: 6 * 7",
            "Thought: done.\nFinal Answer: 42",
        ]
        llm = make_fake_llm(script)

        app_a = create_app(store=RunStore(db_path), llm_call=llm)
        with TestClient(app_a) as client_a:
            resp = client_a.post(
                "/runs", json={"query": "q", "sensitive_tools": ["calculator"]}
            )
            run_id = resp.json()["run_id"]
            assert resp.json()["status"] == "awaiting_approval"

        # client_a's `with` block has exited -- its RunStore connection
        # is closed. A second app, with its own RunStore over the same
        # file, resumes the run with no shared Python state at all.
        app_b = create_app(store=RunStore(db_path), llm_call=llm)
        with TestClient(app_b) as client_b:
            resp = client_b.post(f"/runs/{run_id}/advance", json={"approval": True})
            # One /advance call is one unit of work: this resumes the
            # approval and executes the tool, landing back on
            # "running" -- it does NOT also make the next model call.
            assert resp.json()["status"] == "running"
            assert resp.json()["events"][0]["content"] == "42"

            # A third app -- "worker C" -- finishes the run off with
            # the final model turn, still with no shared state.
            app_c = create_app(store=RunStore(db_path), llm_call=llm)
            with TestClient(app_c) as client_c:
                resp = client_c.post(f"/runs/{run_id}/advance", json={})
                assert resp.json()["status"] == "done"
                assert resp.json()["events"][-1]["content"] == "42"


@pytest.fixture
def real_app_smoke_test(tmp_path, monkeypatch):
    # Sanity check for the module-level `app = create_app()` line in
    # app.py itself -- not the dependency-injected apps every other
    # test in this file uses. Points the *real* provider/store
    # construction at REACT_AGENT_PROVIDER=fake (no API key needed) and
    # a tmp_path db, then imports the module fresh so its module-level
    # `app` object is built under those env vars.
    monkeypatch.setenv("REACT_AGENT_PROVIDER", "fake")
    monkeypatch.setenv("REACT_AGENT_RUNS_DB", str(tmp_path / "real_app.db"))
    import importlib

    import web.app as web_app_module

    importlib.reload(web_app_module)
    return web_app_module.app


def test_default_module_level_app_boots_and_serves_with_fake_provider(real_app_smoke_test):
    with TestClient(real_app_smoke_test) as client:
        resp = client.post("/runs", json={"query": "hello"})
        assert resp.status_code == 201
        assert "[fake provider] received: hello" in resp.json()["events"][-1]["content"]


class TestApiKeyAuth:
    def test_no_api_key_configured_means_open_access(self, tmp_path):
        # Matches the "fake provider, no config needed" demo posture --
        # auth is opt-in via REACT_AGENT_API_KEY/api_key, not on by
        # default.
        with make_client(tmp_path, ["Thought: done.\nFinal Answer: 42"]) as client:
            resp = client.post("/runs", json={"query": "q"})
            assert resp.status_code == 201

    def test_configured_api_key_rejects_missing_header(self, tmp_path):
        with make_client(tmp_path, [], api_key="secret-123") as client:
            resp = client.get("/tools")
            assert resp.status_code == 401

    def test_configured_api_key_rejects_wrong_header(self, tmp_path):
        with make_client(tmp_path, [], api_key="secret-123") as client:
            resp = client.get("/tools", headers={"X-API-Key": "wrong"})
            assert resp.status_code == 401

    def test_configured_api_key_accepts_matching_header(self, tmp_path):
        with make_client(tmp_path, [], api_key="secret-123") as client:
            resp = client.get("/tools", headers={"X-API-Key": "secret-123"})
            assert resp.status_code == 200

    def test_health_never_requires_a_key(self, tmp_path):
        # /health backs liveness probes, which typically can't attach
        # a secret header -- it must stay reachable regardless of
        # auth configuration.
        with make_client(tmp_path, [], api_key="secret-123") as client:
            resp = client.get("/health")
            assert resp.status_code == 200


class TestRateLimiting:
    def test_requests_within_the_limit_all_succeed(self, tmp_path):
        with make_client(
            tmp_path, ["Thought: done.\nFinal Answer: 1"] * 3, rate_limit="3/60"
        ) as client:
            for _ in range(3):
                resp = client.post("/runs", json={"query": "q"})
                assert resp.status_code == 201

    def test_requests_over_the_limit_get_429(self, tmp_path):
        with make_client(
            tmp_path, ["Thought: done.\nFinal Answer: 1"] * 2, rate_limit="2/60"
        ) as client:
            client.post("/runs", json={"query": "q"})
            client.post("/runs", json={"query": "q"})
            resp = client.post("/runs", json={"query": "q"})
            assert resp.status_code == 429

    def test_rate_limit_does_not_apply_to_read_endpoints(self, tmp_path):
        # The limit is scoped to the cost/abuse-bearing endpoints
        # (create_run, advance_run, invoke_tool, run_evals) -- GET /runs
        # and GET /runs/{id} are cheap reads and must not be throttled
        # by the same budget.
        with make_client(tmp_path, [], rate_limit="1/60") as client:
            for _ in range(5):
                resp = client.get("/runs")
                assert resp.status_code == 200

    def test_disabled_rate_limit_allows_unlimited_requests(self, tmp_path):
        with make_client(
            tmp_path, ["Thought: done.\nFinal Answer: 1"] * 5, rate_limit="0/0"
        ) as client:
            for _ in range(5):
                resp = client.post("/runs", json={"query": "q"})
                assert resp.status_code == 201


class TestCorsConfiguration:
    def test_default_cors_allows_no_cross_origin_access(self, tmp_path):
        with make_client(tmp_path, []) as client:
            resp = client.get(
                "/health", headers={"Origin": "https://evil.example.com"}
            )
            # The request itself still succeeds (CORS is enforced by
            # the browser reading response headers, not the server
            # refusing the request) -- what must NOT be present is a
            # matching Access-Control-Allow-Origin for an origin that
            # was never configured.
            assert "access-control-allow-origin" not in {
                k.lower() for k in resp.headers.keys()
            } or resp.headers.get("access-control-allow-origin") != "https://evil.example.com"

    def test_configured_origin_is_reflected(self, tmp_path):
        with make_client(
            tmp_path, [], cors_origins=["https://app.example.com"]
        ) as client:
            resp = client.options(
                "/runs",
                headers={
                    "Origin": "https://app.example.com",
                    "Access-Control-Request-Method": "POST",
                },
            )
            assert resp.headers.get("access-control-allow-origin") == "https://app.example.com"


class TestLlmProviderFailureHandling:
    def test_provider_failure_retries_then_502s(self, tmp_path, monkeypatch):
        # advance() (state.py) retries a failing llm_call with backoff
        # (matching agent.py's iter_agent_steps) before giving up --
        # once retries are exhausted it returns normally with a
        # terminal "llm_error" event rather than raising. The web layer
        # wants stricter semantics than that: _advance_or_502 (web/
        # app.py) promotes that event into a 502, so a provider outage
        # is reported as a provider failure, not a 200/201 with an
        # error event buried in the body.
        no_backoff_sleep(monkeypatch)
        with make_erroring_client(tmp_path, RuntimeError("provider timed out")) as client:
            resp = client.post("/runs", json={"query": "q"})
            assert resp.status_code == 502
            assert "provider timed out" in resp.json()["detail"]

    def test_provider_failure_call_count_matches_default_retries_plus_one(
        self, tmp_path, monkeypatch
    ):
        no_backoff_sleep(monkeypatch)
        calls = []

        def always_fails(messages):
            calls.append(1)
            raise RuntimeError("down")

        store = RunStore(str(tmp_path / "runs.db"))
        # create_app() no longer exposes llm_max_retries -- advance()'s
        # hardcoded default (2 retries) is what every deployment gets.
        app = create_app(store=store, llm_call=always_fails)
        with TestClient(app) as client:
            client.post("/runs", json={"query": "q"})
        # 2 retries means 3 total attempts (the initial call plus 2
        # retries) -- see _call_llm_with_retry's docstring.
        assert len(calls) == 3

    def test_provider_recovers_after_a_transient_failure_within_retry_budget(
        self, tmp_path, monkeypatch
    ):
        # A provider that fails once and then succeeds must NOT surface
        # as llm_error (or a 502) at all -- this is the actual point of
        # adding retries: a transient blip the CLI path already
        # tolerated.
        no_backoff_sleep(monkeypatch)
        attempts = iter([RuntimeError("transient"), "Thought: done.\nFinal Answer: 42"])

        def flaky_then_ok(messages):
            result = next(attempts)
            if isinstance(result, Exception):
                raise result
            return result

        store = RunStore(str(tmp_path / "runs.db"))
        app = create_app(store=store, llm_call=flaky_then_ok)
        with TestClient(app) as client:
            resp = client.post("/runs", json={"query": "q"})
        assert resp.status_code == 201
        body = resp.json()
        assert body["status"] == "done"
        assert body["events"][-1]["content"] == "42"

    def test_provider_failure_during_advance_502s_too(self, tmp_path, monkeypatch):
        # First call (inside create_run) succeeds and parks the run
        # awaiting approval. Resuming from "awaiting_approval" with
        # approval=True executes the tool without a further llm_call
        # (see state.py's advance() docstring), so it's the *next*
        # advance -- the one that asks the model what to do with the
        # tool's result -- where the flaky provider keeps failing, and
        # where the 502 promotion needs to apply just as much as it
        # does on the initial /runs call.
        no_backoff_sleep(monkeypatch)
        store = RunStore(str(tmp_path / "runs.db"))
        calls = iter([
            "Thought: compute it.\nAction: calculator\nAction Input: 6 * 7",
        ])

        def flaky_call(messages):
            try:
                return next(calls)
            except StopIteration:
                raise RuntimeError("provider unreachable")

        app = create_app(store=store, llm_call=flaky_call)
        with TestClient(app) as client:
            run_id = client.post(
                "/runs", json={"query": "q", "sensitive_tools": ["calculator"]}
            ).json()["run_id"]
            approve_resp = client.post(f"/runs/{run_id}/advance", json={"approval": True})
            assert approve_resp.status_code == 200

            resp = client.post(f"/runs/{run_id}/advance", json={})
            assert resp.status_code == 502
            assert "provider unreachable" in resp.json()["detail"]

    def test_run_that_502s_on_creation_is_never_persisted(self, tmp_path, monkeypatch):
        # _advance_or_502 raises before create_run() reaches
        # app.state.store.save(), so a run that fails on its very first
        # advance() never exists as far as the store is concerned --
        # unlike a normal "done" run, there is no run_id a caller could
        # retry/advance/fetch afterward. This replaces a stale test
        # that assumed llm_error still left the run in a persisted
        # "done" state (true before _advance_or_502 started promoting
        # llm_error to an exception; not true anymore).
        no_backoff_sleep(monkeypatch)
        with make_erroring_client(tmp_path, RuntimeError("down")) as client:
            create_resp = client.post("/runs", json={"query": "q"})
            assert create_resp.status_code == 502

            list_resp = client.get("/runs")
            assert list_resp.status_code == 200
            assert list_resp.json() == []


class TestSensitiveToolsServerFloor:
    def test_recommended_sensitive_tools_are_enforced_even_if_omitted(self, tmp_path):
        # RECOMMENDED_SENSITIVE_TOOLS includes "search" (see agent.py).
        # A caller that starts a run with sensitive_tools=[] (or that
        # simply omits "search") must still hit the approval gate the
        # moment the model calls search -- the server floor, not the
        # client's list, is what decides this.
        with make_client(
            tmp_path, ["Thought: look it up.\nAction: search\nAction Input: weather today"]
        ) as client:
            resp = client.post("/runs", json={"query": "q", "sensitive_tools": []})
            assert resp.json()["status"] == "awaiting_approval"

    def test_client_supplied_sensitive_tools_are_still_honored(self, tmp_path):
        with make_client(
            tmp_path, ["Thought: compute it.\nAction: calculator\nAction Input: 6 * 7"]
        ) as client:
            resp = client.post(
                "/runs", json={"query": "q", "sensitive_tools": ["calculator"]}
            )
            assert resp.json()["status"] == "awaiting_approval"


class TestRunsPagination:
    def test_limit_bounds_the_page_size(self, tmp_path):
        with make_client(tmp_path, ["Thought: done.\nFinal Answer: 1"] * 5) as client:
            for _ in range(5):
                client.post("/runs", json={"query": "q"})
            resp = client.get("/runs", params={"limit": 2})
            assert len(resp.json()) == 2

    def test_offset_pages_past_already_seen_rows(self, tmp_path):
        with make_client(tmp_path, ["Thought: done.\nFinal Answer: 1"] * 5) as client:
            run_ids = [
                client.post("/runs", json={"query": "q"}).json()["run_id"] for _ in range(5)
            ]
            page1 = {r["run_id"] for r in client.get("/runs", params={"limit": 2, "offset": 0}).json()}
            page2 = {r["run_id"] for r in client.get("/runs", params={"limit": 2, "offset": 2}).json()}
            assert page1.isdisjoint(page2)
            assert page1 <= set(run_ids)

    def test_limit_is_capped_rather_than_trusted_as_is(self, tmp_path):
        with make_client(tmp_path, ["Thought: done.\nFinal Answer: 1"] * 3) as client:
            for _ in range(3):
                client.post("/runs", json={"query": "q"})
            resp = client.get("/runs", params={"limit": 10_000})
            assert resp.status_code == 200
            assert len(resp.json()) == 3


class TestMemoryNamespaceHeader:
    @pytest.fixture(autouse=True)
    def _scoped_memory_store(self, tmp_path, monkeypatch):
        # Every test in this class exercises recall/remember through
        # the HTTP layer, which resolves DEFAULT_MEMORY_STORE from
        # tools.py's module-level constant, not anything create_app
        # takes as a parameter. Without this, these tests would read
        # and write the real on-disk default (or whatever
        # REACT_AGENT_MEMORY_DB happens to be set to) instead of an
        # isolated tmp_path file -- silently polluting state across
        # test runs rather than failing loudly.
        import react_agent.tools as tools_module

        monkeypatch.setattr(tools_module, "DEFAULT_MEMORY_STORE", str(tmp_path / "mem.db"))

    def test_different_namespaces_do_not_see_each_others_memories(self, tmp_path):
        with make_client(tmp_path, []) as client:
            client.post(
                "/tools/remember/invoke",
                json={"input": "alice likes hiking"},
                headers={"X-Memory-Namespace": "alice"},
            )
            client.post(
                "/tools/remember/invoke",
                json={"input": "bob likes cycling"},
                headers={"X-Memory-Namespace": "bob"},
            )

            alice_resp = client.post(
                "/tools/recall/invoke",
                json={"input": "what does alice like"},
                headers={"X-Memory-Namespace": "alice"},
            )
            bob_resp = client.post(
                "/tools/recall/invoke",
                json={"input": "what does bob like"},
                headers={"X-Memory-Namespace": "bob"},
            )

            assert "hiking" in alice_resp.json()["result"]
            assert "cycling" not in alice_resp.json()["result"]
            assert "cycling" in bob_resp.json()["result"]
            assert "hiking" not in bob_resp.json()["result"]

    def test_omitted_header_falls_back_to_the_default_shared_namespace(self, tmp_path):
        # No X-Memory-Namespace on either call -- must behave exactly
        # like the pre-namespace single-bucket behavior.
        with make_client(tmp_path, []) as client:
            client.post("/tools/remember/invoke", json={"input": "a shared fact"})
            resp = client.post("/tools/recall/invoke", json={"input": "shared fact"})
            assert "a shared fact" in resp.json()["result"]

    def test_namespace_scoping_also_applies_inside_a_run(self, tmp_path):
        # Confirms _advance_or_502's memory_namespace_scope wrapping
        # covers recall/remember called *by the model mid-run*, not
        # just the standalone /tools/{name}/invoke path.
        with make_client(
            tmp_path, ["Thought: save it.\nAction: remember\nAction Input: the sky is blue"]
        ) as client:
            create_resp = client.post(
                "/runs",
                json={"query": "remember this"},
                headers={"X-Memory-Namespace": "run-scope"},
            )
            assert create_resp.status_code == 201

        with make_client(tmp_path, []) as client:
            same_ns = client.post(
                "/tools/recall/invoke",
                json={"input": "sky is blue"},
                headers={"X-Memory-Namespace": "run-scope"},
            )
            other_ns = client.post(
                "/tools/recall/invoke",
                json={"input": "sky is blue"},
                headers={"X-Memory-Namespace": "unrelated"},
            )
            assert "sky is blue" in same_ns.json()["result"]
            assert "No relevant memories" in other_ns.json()["result"]
