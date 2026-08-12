"""LLM provider selection for the web backend.

Chosen server-side via the REACT_AGENT_PROVIDER env var, never accepted
from a request body -- letting an HTTP client pick which paid
provider/API key gets billed per request isn't a decision to expose
over the wire. See react_agent/providers.py for what each real provider
requires (an SDK install, an API key env var).

REACT_AGENT_HF_MODEL: overrides the Hugging Face provider's default
model (only read when REACT_AGENT_PROVIDER=huggingface). Use this to
pin a specific model/backend, e.g.
"deepseek-ai/DeepSeek-V4-Flash-0731:novita", instead of the ":auto"
default in make_huggingface_call. Left unset, that default applies.
"""
from __future__ import annotations

import os
from typing import Dict, List

from react_agent.agent import LLMCall


def _fake_llm_call(messages: List[Dict[str, str]]) -> str:
    """Deterministic placeholder used when REACT_AGENT_PROVIDER is unset
    (the default) or explicitly "fake". Lets the server boot, be smoke
    tested, and demoed end-to-end -- including the approval flow, since
    a scripted "Action: calculator" response would work here too -- with
    zero API keys configured. Always answers on the first turn with a
    canned Final Answer that names itself as a placeholder, so it can
    never be mistaken for a working model integration mid-demo.
    """
    query = messages[1]["content"] if len(messages) > 1 else ""
    return (
        "Thought: no real model is configured "
        "(set REACT_AGENT_PROVIDER to enable one).\n"
        f"Final Answer: [fake provider] received: {query}"
    )


def get_llm_call() -> LLMCall:
    """Builds the LLMCall this server uses for every run, chosen once
    from REACT_AGENT_PROVIDER: "openai" | "anthropic" | "xai" |
    "huggingface" | "fake" (default "fake"). Called once at app
    startup (see app.py's lifespan), not per-request -- a real adapter
    holds a persistent SDK client that shouldn't be rebuilt on every
    call. A missing SDK install or API key surfaces immediately when
    the server starts, not on some later user's first request.
    """
    provider = os.environ.get("REACT_AGENT_PROVIDER", "fake").lower()
    if provider == "fake":
        return _fake_llm_call
    if provider == "openai":
        from react_agent.providers import make_openai_call
        return make_openai_call()
    if provider == "anthropic":
        from react_agent.providers import make_anthropic_call
        return make_anthropic_call()
    if provider == "xai":
        from react_agent.providers import make_xai_call
        return make_xai_call()
    if provider == "huggingface":
        from react_agent.providers import make_huggingface_call
        hf_model = os.environ.get("REACT_AGENT_HF_MODEL")
        return make_huggingface_call(model=hf_model) if hf_model else make_huggingface_call()
    raise ValueError(
        f"Unknown REACT_AGENT_PROVIDER {provider!r}; expected one of "
        "openai, anthropic, xai, huggingface, fake."
    )
