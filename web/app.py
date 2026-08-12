"""FastAPI backend wiring RunStore + start_agent()/advance() into HTTP
endpoints -- the actual "web layer" state.py's and store.py's
docstrings described but deliberately didn't build, since that's an
infrastructure/framework decision separate from the agent loop itself.

Endpoint shape mirrors exactly the loop those docstrings promised:

    POST   /runs                  -> start_agent() + one advance()
    POST   /runs/{run_id}/advance -> load, advance(approval=...), save
    GET    /runs/{run_id}         -> load, return full state
    GET    /runs                  -> RunStore.list_summaries() (paginated)
    DELETE /runs/{run_id}         -> RunStore.delete()
    GET    /tools                 -> TOOL_SCHEMAS, for a UI to introspect
    POST   /tools/{name}/invoke   -> call a tool directly, outside any run
    POST   /evals/run             -> runs eval/eval_agent.py's CASES against this server's own provider
    GET    /health                -> liveness + which provider is live
    GET    /                      -> the bundled single-page UI (web/static/index.html)

Every handler is load -> do one unit of work -> save -> return. No
handler holds an agent run in memory between requests, so any worker
process behind a load balancer can serve any request for any run_id --
which was the entire point of state.py's design (see its module
docstring for the failure mode -- a paused generator pinned to one
worker's stack -- this replaces).

Run with:  uvicorn web.app:app --reload
Requires:  pip install -r web/requirements.txt

REACT_AGENT_PROVIDER selects the model (openai/anthropic/xai/
huggingface/fake -- see llm.py; default "fake" needs no API key so the
server boots and is demoable out of the box).
REACT_AGENT_RUNS_DB selects the sqlite file RunStore persists to
(default "agent_runs.db" in the working directory).

--- Security/operational configuration added on top of the original
prototype (see each section below for the "why"; none of this changes
behavior for a caller who leaves the env vars unset, so local/demo use
is unaffected) ---

REACT_AGENT_API_KEY: if set, every endpoint except /health requires an
    `X-API-Key` header matching this value. If unset, the API is
    unauthenticated (fine for local/demo use, NOT fine for anything
    reachable off localhost).
REACT_AGENT_CORS_ORIGINS: comma-separated list of allowed origins for
    CORS (e.g. "https://app.example.com,https://staging.example.com").
    If unset, defaults to no cross-origin access at all rather than
    "*" -- see the CORSMiddleware call below for why the previous
    wildcard was a real risk once an API key exists.
REACT_AGENT_RATE_LIMIT: "<requests>/<window_seconds>" applied per
    client IP to the cost-bearing endpoints (POST /runs, POST
    /runs/{id}/advance, POST /tools/{name}/invoke, POST /evals/run --
    the four that can trigger a paid LLM call or run arbitrary tool
    input). Default "30/60". Set to "0/0" to disable (e.g. in tests).

POST /evals/run is the most expensive single request this server
exposes: it runs every case in eval/eval_agent.py's CASES against this
process's own configured llm_call (never a caller-chosen provider --
see web/llm.py's docstring for why provider selection stays
server-side), and each case can itself take several LLM calls (see
eval_agent.py's run_case). One POST here counts as exactly one hit
against REACT_AGENT_RATE_LIMIT even though it can make dozens of real
provider calls internally -- the limiter isn't a substitute for
knowing this endpoint is expensive before you call it with a paid
provider configured. With REACT_AGENT_PROVIDER=fake (the default),
every case is expected to *fail*, since the fake provider always
echoes the query back rather than attempting a real answer -- that is
correct, honest output, not a bug in the endpoint.

X-Memory-Namespace (request header, not an env var): scopes recall()/
    remember() calls made via POST /tools/{name}/invoke, POST /runs, and
    POST /runs/{id}/advance to a caller-chosen namespace, so two callers
    who each send a different value never read each other's memories.
    Defaults to memory.DEFAULT_NAMESPACE ("default") if omitted -- the
    same single-shared-bucket behavior as before namespacing existed.
    This partitions honest callers from each other; it is not an auth
    mechanism (nothing verifies a namespace claim is genuine) -- see
    tools.py's memory_namespace_scope() docstring.
"""
from __future__ import annotations

import os
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from pathlib import Path
from threading import Lock
from typing import Any, Dict, List, Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from react_agent.agent import RECOMMENDED_SENSITIVE_TOOLS, LLMCall
from react_agent.memory import DEFAULT_NAMESPACE
from react_agent.state import AgentState, advance, start_agent
from react_agent.store import RunStore, new_run_id
from react_agent.tools import TOOL_SCHEMAS, TOOLS, memory_namespace_scope

from .llm import get_llm_call

RUNS_DB_PATH = os.environ.get("REACT_AGENT_RUNS_DB", "agent_runs.db")
_STATIC_DIR = Path(__file__).resolve().parent / "static"
_INDEX_HTML_PATH = _STATIC_DIR / "index.html"


def _parse_rate_limit(spec: str) -> Optional[tuple[int, float]]:
    """Parses "requests/window_seconds" into (requests, window). Returns
    None (disabled) for "0/0" or anything malformed, rather than raising
    at import time over a bad env var -- a typo here should not take the
    whole process down before uvicorn even starts.
    """
    try:
        requests_str, window_str = spec.split("/", 1)
        max_requests, window = int(requests_str), float(window_str)
    except (ValueError, AttributeError):
        return None
    if max_requests <= 0 or window <= 0:
        return None
    return max_requests, window


class _RateLimiter:
    """Fixed-window-ish per-key rate limiter, in-process memory only.

    Deliberately simple (a deque of timestamps per key, pruned on each
    check) rather than a sliding-window/token-bucket library, since the
    goal here is "stop one caller from hammering paid LLM calls or the
    tool-invoke endpoint," not perfectly smooth traffic shaping.

    Explicit limitation, not silently glossed over: this state is
    per-process. Running multiple uvicorn workers (or multiple
    replicas behind a load balancer) means each process enforces its
    own independent limit, so the *effective* ceiling is
    `max_requests * worker_count`, not `max_requests`. That's an
    acceptable bound for a single-process demo/small deployment; a
    real multi-worker production deployment needs a shared store
    (Redis `INCR`+`EXPIRE`, or a gateway-level limiter) instead of this
    class. Documented rather than hidden, so nobody mistakes this for
    a distributed-safe guarantee it does not provide.
    """

    def __init__(self, max_requests: int, window_seconds: float):
        self.max_requests = max_requests
        self.window_seconds = window_seconds
        self._hits: Dict[str, deque] = defaultdict(deque)
        self._lock = Lock()

    def allow(self, key: str, now: Optional[float] = None) -> bool:
        now = time.monotonic() if now is None else now
        with self._lock:
            hits = self._hits[key]
            cutoff = now - self.window_seconds
            while hits and hits[0] < cutoff:
                hits.popleft()
            if len(hits) >= self.max_requests:
                return False
            hits.append(now)
            return True


# --- request/response models --------------------------------------------

class StartRunRequest(BaseModel):
    query: str = Field(min_length=1, max_length=4_000)
    max_steps: int = Field(default=10, ge=1, le=100)
    sensitive_tools: List[str] = Field(default_factory=list)
    max_history_turns: Optional[int] = Field(default=None, ge=0)


class AdvanceRequest(BaseModel):
    # Only meaningful (and required) when the run is currently
    # "awaiting_approval" -- see advance_run()'s 400 response below for
    # what happens if it's omitted at the wrong time.
    approval: Optional[bool] = None


class RunEventsResponse(BaseModel):
    run_id: str
    status: str
    events: List[Dict[str, Any]]


class RunSummary(BaseModel):
    run_id: str
    status: str
    step: Optional[int] = None
    max_steps: Optional[int] = None
    result: Optional[str] = None


class RunDetail(BaseModel):
    run_id: str
    status: str
    step: int
    max_steps: int
    pending_action: Optional[str]
    pending_action_input: Optional[str]
    result: Optional[str]
    messages: List[Dict[str, str]]


class ToolInvokeRequest(BaseModel):
    input: str = Field(default="", max_length=4_000)


class ToolInvokeResponse(BaseModel):
    result: str


class EvalCaseResult(BaseModel):
    name: str
    passed: bool
    turns: int
    elapsed_s: float
    status: str
    final_answer: Optional[str]


class EvalSuiteResponse(BaseModel):
    provider: str
    passed: int
    total: int
    avg_turns: float
    avg_elapsed_s: float
    cases: List[EvalCaseResult]


def _to_detail(run_id: str, state: AgentState) -> RunDetail:
    return RunDetail(
        run_id=run_id,
        status=state.status,
        step=state.step,
        max_steps=state.max_steps,
        pending_action=state.pending_action,
        pending_action_input=state.pending_action_input,
        result=state.result,
        messages=state.messages,
    )


# --- app factory ----------------------------------------------------------

def create_app(
    store: Optional[RunStore] = None,
    llm_call: Optional[LLMCall] = None,
    api_key: Optional[str] = None,
    cors_origins: Optional[List[str]] = None,
    rate_limit: Optional[str] = None,
) -> FastAPI:
    """Builds the FastAPI app. `store`/`llm_call` are dependency-
    injected the same way `llm_call` is injected into `run_agent`
    elsewhere in this package: pass a RunStore over a tmp_path sqlite
    file and a deterministic fake llm_call in tests (see
    tests/test_web_app.py), and leave both None for the real,
    env-var-selected provider and on-disk RunStore `uvicorn web.app:app`
    uses.

    `api_key`/`cors_origins`/`rate_limit` are likewise overridable for
    tests; left None they fall back to the REACT_AGENT_API_KEY /
    REACT_AGENT_CORS_ORIGINS / REACT_AGENT_RATE_LIMIT env vars (see
    module docstring).

    Construction of the *real* store/llm_call is deferred to the
    lifespan startup hook below, not done here at call time -- so
    merely importing this module (as tests that only want `create_app`
    do) never touches disk or reads provider env vars; only actually
    starting the app (via `uvicorn`, or `with TestClient(app):`) does.
    """
    owns_store = store is None
    resolved_api_key = api_key if api_key is not None else os.environ.get("REACT_AGENT_API_KEY")
    if cors_origins is not None:
        resolved_cors_origins = cors_origins
    else:
        env_origins = os.environ.get("REACT_AGENT_CORS_ORIGINS", "")
        resolved_cors_origins = [o.strip() for o in env_origins.split(",") if o.strip()]
    resolved_rate_limit_spec = (
        rate_limit if rate_limit is not None else os.environ.get("REACT_AGENT_RATE_LIMIT", "30/60")
    )
    parsed_rate_limit = _parse_rate_limit(resolved_rate_limit_spec)
    limiter = _RateLimiter(*parsed_rate_limit) if parsed_rate_limit else None

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.store = store if store is not None else RunStore(RUNS_DB_PATH)
        app.state.llm_call = llm_call if llm_call is not None else get_llm_call()
        # Purely informational (see /health below) -- never used to pick
        # behavior, only so a UI can report which provider is actually
        # live instead of a hardcoded label that could quietly go
        # stale the moment REACT_AGENT_PROVIDER changes.
        app.state.provider_name = os.environ.get("REACT_AGENT_PROVIDER", "fake")
        yield
        if owns_store:
            app.state.store.close()

    app = FastAPI(title="Pulse Agent API", version="0.1.0", lifespan=lifespan)

    # CORS: no origins allowed unless explicitly configured. The
    # original `allow_origins=["*"]` combined with `allow_methods=["*"]`
    # / `allow_headers=["*"]` meant literally any website a user's
    # browser visited could call this API on the user's behalf -- with
    # no API key configured that's an open read/write API for anyone;
    # with one configured it's still exploitable if the key is ever
    # sent from a browser context (a cookie or a JS-visible header),
    # since CORS is what stops another origin's page from *reading the
    # response*, not from sending the request. There's no way to get
    # "safe wildcard" here, so the default is deny-by-default, opt in
    # per deployment via REACT_AGENT_CORS_ORIGINS.
    app.add_middleware(
        CORSMiddleware,
        allow_origins=resolved_cors_origins,
        allow_credentials=bool(resolved_cors_origins),
        allow_methods=["GET", "POST", "DELETE"],
        allow_headers=["Content-Type", "X-API-Key"],
    )

    def require_api_key(x_api_key: Optional[str] = Header(default=None)) -> None:
        """No-op (auth disabled) when REACT_AGENT_API_KEY/api_key isn't
        set -- matches this project's "fake provider, no config needed"
        demo-first posture. Once a key IS configured, every dependent
        route requires a matching `X-API-Key` header; a constant-time
        comparison isn't used here because this is a single shared
        secret compared against a fixed number of requests, not a
        per-user password hash the realistic risk here is "forgot to
        set the env var," not a timing side-channel on this endpoint.
        """
        if resolved_api_key is None:
            return
        if x_api_key != resolved_api_key:
            raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key header")

    def resolve_namespace(x_memory_namespace: Optional[str] = Header(default=None)) -> str:
        """Reads the `X-Memory-Namespace` header (see module docstring),
        falling back to memory.DEFAULT_NAMESPACE when the caller doesn't
        send one unset behaves exactly like namespacing doesn't
        exist, one shared bucket, matching the pre-namespace default.
        """
        return x_memory_namespace or DEFAULT_NAMESPACE

    def rate_limited(request: Request) -> None:
        """Applied only to the three endpoints that can trigger a real
        LLM call or execute tool input (create_run, advance_run,
        invoke_tool) -- GET/list/delete endpoints are cheap reads/writes
        against RunStore and aren't the abuse/cost vector rate limiting
        exists for here. See _RateLimiter's docstring for the
        per-process caveat.
        """
        if limiter is None:
            return
        client_key = request.client.host if request.client else "unknown"
        if not limiter.allow(client_key):
            raise HTTPException(
                status_code=429,
                detail=(
                    f"Rate limit exceeded: max {limiter.max_requests} requests "
                    f"per {limiter.window_seconds:.0f}s. Try again shortly."
                ),
            )

    @app.get("/health")
    def health() -> Dict[str, str]:
        return {"status": "ok", "provider": app.state.provider_name}

    @app.get("/", response_class=HTMLResponse, include_in_schema=False)
    def serve_ui() -> HTMLResponse:
        """Serves the bundled single-page UI (web/static/index.html) at
        the API's own root, same-origin with every /runs, /tools, and
        /health call it makes. Deliberately not behind require_api_key:
        the page itself is static markup with no data in it -- serving
        it costs nothing an unauthenticated caller couldn't already get
        by downloading index.html directly out of the repo, and gating
        it would just break the page for a browser that hasn't been
        taught to send X-API-Key on its very first GET.

        Reads the file from disk on every request rather than caching
        the contents at startup, so editing index.html and refreshing
        the browser picks up the change without restarting uvicorn --
        this is a small, local-dev-facing static asset, not a
        high-throughput route worth optimizing.

        404s with a clear message rather than a raw FileNotFoundError
        if web/static/index.html is missing (e.g. someone copied only
        app.py out of the repo) -- import-time failures here would take
        down every route, not just this one, for something that should
        only affect the UI.
        """
        if not _INDEX_HTML_PATH.exists():
            raise HTTPException(
                status_code=404,
                detail=f"UI not found at {_INDEX_HTML_PATH} -- is web/static/index.html present?",
            )
        return HTMLResponse(_INDEX_HTML_PATH.read_text(encoding="utf-8"))

    @app.get("/tools", dependencies=[Depends(require_api_key)])
    def list_tools() -> Dict[str, Dict[str, Any]]:
        """Tool name -> its Pydantic input schema (JSON Schema), so a
        UI can introspect what's callable without importing this
        package's internals.
        """
        return {name: schema.model_json_schema() for name, schema in TOOL_SCHEMAS.items()}

    @app.post(
        "/tools/{name}/invoke",
        response_model=ToolInvokeResponse,
        dependencies=[Depends(require_api_key), Depends(rate_limited)],
    )
    def invoke_tool(
        name: str,
        body: ToolInvokeRequest,
        namespace: str = Depends(resolve_namespace),
    ) -> ToolInvokeResponse:
        """Actually calls a tool outside of any agent run -- backs a
        UI's "try this tool by hand" sandbox. Unlike a tool call inside
        `advance()`, there's no agent loop here to turn an exception
        into an Observation string, so that happens here instead: any
        exception the tool raises (ValueError from its own Pydantic
        validation, or e.g. calculator's deliberately-uncaught
        ZeroDivisionError, see tools.py's docstring for why that one
        isn't caught inside the tool itself) becomes a 400 with the
        exception message, not a 500.

        Wrapped in memory_namespace_scope() so a direct recall/remember
        invoke not just one made mid-run by the model honors the
        caller's X-Memory-Namespace header instead of falling through to
        the single shared default bucket.
        """
        tool_fn = TOOLS.get(name)
        if tool_fn is None:
            raise HTTPException(status_code=404, detail=f"No tool named {name!r}")
        try:
            with memory_namespace_scope(namespace):
                result = str(tool_fn(body.input))
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return ToolInvokeResponse(result=result)

    @app.post(
        "/evals/run",
        response_model=EvalSuiteResponse,
        dependencies=[Depends(require_api_key), Depends(rate_limited)],
    )
    def run_evals() -> EvalSuiteResponse:
        """Runs every case in eval/eval_agent.py's CASES against this
        process's own app.state.llm_call, the same provider /health
        and every /runs call already use, never a caller-chosen one
        (see module docstring's POST /evals/run section for why: this
        can trigger a real, paid provider call per case, sometimes
        several, and letting an HTTP request pick which API key gets
        billed is exactly the thing get_llm_call()'s docstring already
        argues against for the ordinary /runs path).

        eval/ has no __init__.py (this project isn't set up as an
        installable package. see pyproject.toml), so eval_agent is
        imported the same way tests/test_eval_harness.py does: append
        eval/ to sys.path, then a plain module import. Done lazily
        inside this handler rather than at module load time, so
        merely importing web.app (every test in this suite does) never
        pays this cost or risks a sys.path side effect for callers who
        never hit this endpoint.

        run_case's own exceptions (a case's check() predicate raising,
        a genuinely broken provider adapter) surface as a 502 rather
        than an unhandled 500 the same "a real external call failed"
        semantics _advance_or_502 already applies to /runs, applied
        here for the same reason.
        """
        import sys as _sys
        from pathlib import Path as _Path

        eval_dir = str((_Path(__file__).resolve().parent.parent / "eval"))
        if eval_dir not in _sys.path:
            _sys.path.insert(0, eval_dir)
        from eval_agent import CASES, run_case  # noqa: E402 -- see docstring above

        try:
            results = [run_case(case, app.state.llm_call) for case in CASES]
        except Exception as exc:
            raise HTTPException(
                status_code=502, detail=f"Eval suite failed to complete: {exc}"
            ) from exc

        total = len(results)
        passed = sum(1 for r in results if r["passed"])
        avg_turns = sum(r["turns"] for r in results) / total if total else 0.0
        avg_elapsed = sum(r["elapsed_s"] for r in results) / total if total else 0.0
        return EvalSuiteResponse(
            provider=app.state.provider_name,
            passed=passed,
            total=total,
            avg_turns=avg_turns,
            avg_elapsed_s=avg_elapsed,
            cases=[EvalCaseResult(**r) for r in results],
        )

    def _advance_or_502(state: AgentState, approval: Optional[bool] = None):
        """Wraps `advance()` so a real provider failure (network error,
        malformed response, auth failure at the SDK level, provider
        timeout) surfaces as a controlled 502 instead of an unhandled
        500 or a silent 200. Without this, `advance`'s call into
        `app.state.llm_call` was the one "happy path only" gap in this
        handler: every other failure mode (bad run_id, wrong status,
        bad input) already had an explicit HTTPException, but a flaky
        provider did not.

        `advance()` itself never raises on a provider failure -- it
        retries with backoff and, once exhausted, returns normally with
        a terminal `{"type": "llm_error", ...}` event (see state.py) so
        that a non-web caller like `iter_agent_steps` can report the
        failure through its normal event stream instead of an
        exception. The web layer wants stricter semantics than that
        (a provider outage is a 502, not a 200 with an error event), so
        this wrapper also promotes an `llm_error` event to an
        HTTPException.
        """
        try:
            new_state, events = advance(state, app.state.llm_call, approval=approval)
        except Exception as exc:
            raise HTTPException(
                status_code=502, detail=f"LLM provider call failed: {exc}"
            ) from exc
        for event in events:
            if event["type"] == "llm_error":
                raise HTTPException(
                    status_code=502,
                    detail=f"LLM provider call failed: {event['content']}",
                )
        return new_state, events

    @app.post(
        "/runs",
        response_model=RunEventsResponse,
        status_code=201,
        dependencies=[Depends(require_api_key), Depends(rate_limited)],
    )
    def create_run(
        body: StartRunRequest, namespace: str = Depends(resolve_namespace)
    ) -> RunEventsResponse:
        run_id = new_run_id()
        # Server-side floor on which tools require human approval.
        # `sensitive_tools` in the request body is entirely
        # caller-supplied -- trusting it as the *whole* policy means any
        # caller (or a buggy/compromised frontend) can bypass the
        # human-in-the-loop gate for a tool this deployment considers
        # sensitive simply by omitting it from the list. Unioning with
        # RECOMMENDED_SENSITIVE_TOOLS (see agent.py) makes the client's
        # list additive-only: it can widen the approval gate, never
        # narrow it below the server's own floor.
        sensitive_tools = sorted(set(body.sensitive_tools) | set(RECOMMENDED_SENSITIVE_TOOLS))
        state = start_agent(
            body.query,
            max_steps=body.max_steps,
            sensitive_tools=sensitive_tools,
            max_history_turns=body.max_history_turns,
        )
        with memory_namespace_scope(namespace):
            state, events = _advance_or_502(state)
        app.state.store.save(run_id, state)
        return RunEventsResponse(run_id=run_id, status=state.status, events=events)

    @app.post(
        "/runs/{run_id}/advance",
        response_model=RunEventsResponse,
        dependencies=[Depends(require_api_key), Depends(rate_limited)],
    )
    def advance_run(
        run_id: str,
        body: AdvanceRequest,
        namespace: str = Depends(resolve_namespace),
    ) -> RunEventsResponse:
        state = app.state.store.load(run_id)
        if state is None:
            raise HTTPException(status_code=404, detail=f"No run {run_id!r}")
        if state.status == "done":
            raise HTTPException(status_code=409, detail="Run has already finished")
        if state.status == "awaiting_approval" and body.approval is None:
            raise HTTPException(
                status_code=400,
                detail=(
                    "Run is awaiting_approval; POST "
                    '{"approval": true} or {"approval": false} to resume it.'
                ),
            )
        with memory_namespace_scope(namespace):
            state, events = _advance_or_502(state, approval=body.approval)
        app.state.store.save(run_id, state)
        return RunEventsResponse(run_id=run_id, status=state.status, events=events)

    @app.get("/runs/{run_id}", response_model=RunDetail, dependencies=[Depends(require_api_key)])
    def get_run(run_id: str) -> RunDetail:
        state = app.state.store.load(run_id)
        if state is None:
            raise HTTPException(status_code=404, detail=f"No run {run_id!r}")
        return _to_detail(run_id, state)

    @app.get("/runs", response_model=List[RunSummary], dependencies=[Depends(require_api_key)])
    def list_runs(
        status: Optional[str] = None,
        limit: int = 50,
        offset: int = 0,
    ) -> List[RunSummary]:
        """`limit`/`offset` bound how many rows a single call can pull
        out of RunStore. Without them, GET /runs returned every run
        ever saved in one response -- cheap at a handful of runs, but an
        unbounded (and unboundedly slow/large) response once a
        deployment has accumulated thousands of them. `limit` is capped
        at 200 rather than trusted as-is, so a caller can't request an
        arbitrarily large page and reintroduce the same problem one
        query param at a time.
        """
        limit = max(1, min(limit, 200))
        offset = max(0, offset)
        summaries = app.state.store.list_summaries(status=status)
        page = summaries[offset : offset + limit]
        return [RunSummary(**s) for s in page]

    @app.delete("/runs/{run_id}", status_code=204, dependencies=[Depends(require_api_key)])
    def delete_run(run_id: str) -> None:
        if app.state.store.load(run_id) is None:
            raise HTTPException(status_code=404, detail=f"No run {run_id!r}")
        app.state.store.delete(run_id)

    return app


# What `uvicorn web.app:app` imports. Building it here is better, see
# create_app()'s docstring for why this line alone doesn't construct a
# RunStore or select a provider.
app = create_app()
