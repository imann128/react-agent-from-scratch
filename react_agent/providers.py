"""Provider adapters: turn a real LLM SDK into an `agent.LLMCall`.

SDK imports are local to each function so that neither `openai` nor
`anthropic` is a hard dependency of the core package - you only need
the one you actually use. This is also why they're not in
requirements.txt; install whichever you need separately.
"""
from __future__ import annotations

from typing import Dict, List


def make_openai_call(
    model: str = "gpt-4o",
    temperature: float = 0.0,
    base_url: str | None = None,
    api_key: str | None = None,
    timeout: float = 30.0,
):
    """Requires: pip install openai.

    Works with OpenAI itself, or any OpenAI-compatible endpoint (xAI's
    Grok, Groq, etc.) if you pass base_url/api_key - see make_xai_call
    below for a ready-made example. With no arguments, reads
    OPENAI_API_KEY from the env and talks to OpenAI as normal.

    `timeout` bounds each call (default 30s). Without it, the SDK's own
    default is much longer (openai-python defaults to 10 minutes), so a
    slow/hung provider response ties up whatever thread called this --
    in web/app.py that's a FastAPI worker thread from a small fixed
    pool, so a handful of hung requests is enough to starve every other
    request the process is trying to serve.
    """
    from openai import OpenAI

    client = OpenAI(base_url=base_url, api_key=api_key, timeout=timeout)

    def call(messages: List[Dict[str, str]]) -> str:
        resp = client.chat.completions.create(
            model=model, messages=messages, temperature=temperature
        )
        return resp.choices[0].message.content

    return call


def make_xai_call(model: str = "grok-4.1-fast", temperature: float = 0.0, timeout: float = 30.0):
    """Requires: pip install openai, and XAI_API_KEY set in the env.

    xAI's Grok API is OpenAI-compatible: same client library, just a
    different base_url. Default model is grok-4.1-fast (cheap, high
    context, good for testing the loop); pass model="grok-4.3" for
    xAI's flagship reasoning model instead. Verify current model names
    at https://docs.x.ai if this has changed since Aug 2026.
    """
    import os

    return make_openai_call(
        model=model,
        temperature=temperature,
        base_url="https://api.x.ai/v1",
        api_key=os.environ.get("XAI_API_KEY"),
        timeout=timeout,
    )


def make_huggingface_call(
    model: str = "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B:auto",
    temperature: float = 0.1,
    timeout: float = 30.0,
):
    """Requires: pip install openai, and HF_TOKEN set in the env.

    Hugging Face's inference router is OpenAI-compatible too, same
    pattern as make_xai_call: same client library, different base_url.
    The ":auto" suffix on the model name lets HF route to whichever
    backend currently serves that model fastest.

    Reasoning models in the DeepSeek-R1 family emit a
    <think>...</think> block of internal chain-of-thought before their
    actual ReAct-formatted output. That's handled in parser.py, not
    here: parse_step() strips <think> content before matching
    Action/Final Answer patterns (so reasoning prose mentioning those
    words in passing can't be misparsed as a real decision) and
    surfaces it separately as ParsedStep.reasoning. No special handling
    is needed in this adapter - it just returns the model's raw text
    like any other provider call.
    """
    import os

    return make_openai_call(
        model=model,
        temperature=temperature,
        base_url="https://router.huggingface.co/v1",
        api_key=os.environ.get("HF_TOKEN"),
        timeout=timeout,
    )


def make_anthropic_call(model: str = "claude-sonnet-5", max_tokens: int = 1000, timeout: float = 30.0):
    """Requires: pip install anthropic, and ANTHROPIC_API_KEY set in the env.

    The Anthropic API takes `system` as a top-level argument rather than
    a message with role "system", so it's pulled out of the list here.

    `timeout` bounds each call (default 30s) for the same reason as
    make_openai_call: an unbounded provider call can pin a FastAPI
    worker thread indefinitely.
    """
    from anthropic import Anthropic

    client = Anthropic(timeout=timeout)

    def call(messages: List[Dict[str, str]]) -> str:
        system = next((m["content"] for m in messages if m["role"] == "system"), None)
        convo = [m for m in messages if m["role"] != "system"]
        resp = client.messages.create(
            model=model,
            max_tokens=max_tokens,
            system=system,
            messages=convo,
        )
        return "".join(block.text for block in resp.content if block.type == "text")

    return call
