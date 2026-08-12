"""Tests for providers.py.

Before this file, providers.py had zero test coverage: `openai` and
`anthropic` are intentionally not hard dependencies (see providers.py's
module docstring), and requirements-dev.txt - which is exactly what CI
installs (see .github/workflows/ci.yml) - never installs them either. That
means a typo or an API-shape drift in either adapter (e.g. reading
`resp.choices[0].text` instead of `resp.choices[0].message.content`) could
sit broken indefinitely without anything ever exercising the code.

Since the SDKs are lazily imported *inside* each factory function (`from
openai import OpenAI` at call time, not at module load time), we can stub
minimal fake `openai`/`anthropic` modules into `sys.modules` before calling
the factory - no real SDK install and no network access required. This
mirrors the fake-LLM pattern already used in test_agent.py.
"""
from __future__ import annotations

import sys
import types

import pytest

from react_agent.providers import (
    make_anthropic_call,
    make_huggingface_call,
    make_openai_call,
    make_xai_call,
)


# --- OpenAI-compatible adapter (also covers xAI, which reuses it) --------

class _FakeOpenAIResponse:
    def __init__(self, content):
        message = types.SimpleNamespace(content=content)
        choice = types.SimpleNamespace(message=message)
        self.choices = [choice]


class _FakeOpenAIClient:
    def __init__(self, base_url=None, api_key=None, timeout=None):
        self.base_url = base_url
        self.api_key = api_key
        self.timeout = timeout
        self.last_create_kwargs = None
        self.chat = types.SimpleNamespace(
            completions=types.SimpleNamespace(create=self._create)
        )

    def _create(self, **kwargs):
        self.last_create_kwargs = kwargs
        return _FakeOpenAIResponse("fake reply")


@pytest.fixture
def fake_openai_module(monkeypatch):
    created_clients = []

    def fake_OpenAI(base_url=None, api_key=None, timeout=None):
        client = _FakeOpenAIClient(base_url=base_url, api_key=api_key, timeout=timeout)
        created_clients.append(client)
        return client

    fake_module = types.SimpleNamespace(OpenAI=fake_OpenAI)
    monkeypatch.setitem(sys.modules, "openai", fake_module)
    return created_clients


def test_openai_call_returns_message_content(fake_openai_module):
    llm_call = make_openai_call(model="gpt-4o", temperature=0.5)
    messages = [{"role": "user", "content": "hi"}]
    result = llm_call(messages)

    assert result == "fake reply"
    client = fake_openai_module[0]
    assert client.last_create_kwargs["model"] == "gpt-4o"
    assert client.last_create_kwargs["temperature"] == 0.5
    assert client.last_create_kwargs["messages"] is messages


def test_openai_call_defaults_have_no_base_url_or_key(fake_openai_module):
    # With no arguments, should read from env inside the SDK (base_url and
    # api_key passed through as None, letting the OpenAI client fall back
    # to OPENAI_API_KEY itself) rather than silently defaulting to
    # something else.
    make_openai_call()
    client = fake_openai_module[0]
    assert client.base_url is None
    assert client.api_key is None


def test_openai_call_defaults_to_a_bounded_timeout(fake_openai_module):
    # Regression guard: the openai SDK's own default timeout is 10
    # minutes, which is long enough to pin a FastAPI worker thread on a
    # hung provider response. make_openai_call must pass its own,
    # much shorter default through rather than leaving the SDK default
    # in place.
    make_openai_call()
    client = fake_openai_module[0]
    assert client.timeout == 30.0


def test_openai_call_accepts_custom_timeout(fake_openai_module):
    make_openai_call(timeout=5.0)
    client = fake_openai_module[0]
    assert client.timeout == 5.0


def test_xai_call_sets_xai_base_url_and_reads_env_key(fake_openai_module, monkeypatch):
    monkeypatch.setenv("XAI_API_KEY", "xai-secret-123")
    llm_call = make_xai_call()
    llm_call([{"role": "user", "content": "hi"}])

    client = fake_openai_module[0]
    assert client.base_url == "https://api.x.ai/v1"
    assert client.api_key == "xai-secret-123"
    assert client.last_create_kwargs["model"] == "grok-4.1-fast"


def test_xai_call_missing_env_key_passes_none_not_crash(fake_openai_module, monkeypatch):
    # No API key set: make_xai_call should not raise at construction time
    # (matches make_openai_call's "read from env inside the SDK" pattern),
    # it should pass None through and let the real SDK/API surface the
    # auth error, not fail with an unrelated exception here.
    monkeypatch.delenv("XAI_API_KEY", raising=False)
    make_xai_call()
    client = fake_openai_module[0]
    assert client.api_key is None


def test_huggingface_call_sets_router_base_url_and_reads_env_token(
    fake_openai_module, monkeypatch
):
    monkeypatch.setenv("HF_TOKEN", "hf_secret_456")
    llm_call = make_huggingface_call()
    llm_call([{"role": "user", "content": "hi"}])

    client = fake_openai_module[0]
    assert client.base_url == "https://router.huggingface.co/v1"
    assert client.api_key == "hf_secret_456"
    assert client.last_create_kwargs["model"] == "deepseek-ai/DeepSeek-R1-Distill-Qwen-32B:auto"


def test_huggingface_call_missing_env_token_passes_none_not_crash(
    fake_openai_module, monkeypatch
):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    make_huggingface_call()
    client = fake_openai_module[0]
    assert client.api_key is None


def test_huggingface_call_accepts_custom_model_and_temperature(fake_openai_module):
    llm_call = make_huggingface_call(model="some-other-model", temperature=0.7)
    llm_call([{"role": "user", "content": "hi"}])
    client = fake_openai_module[0]
    assert client.last_create_kwargs["model"] == "some-other-model"
    assert client.last_create_kwargs["temperature"] == 0.7


def test_huggingface_call_returns_message_content_unmodified(fake_openai_module):
    # The adapter itself does no <think>-tag handling -- that's parser.py's
    # job (see tests/test_parser.py). This confirms the adapter is a
    # plain pass-through of whatever text the model/router returns,
    # think-tags or not, same contract as make_openai_call.
    llm_call = make_huggingface_call()
    result = llm_call([{"role": "user", "content": "hi"}])
    assert result == "fake reply"


# --- Anthropic adapter ----------------------------------------------------

class _FakeAnthropicResponse:
    def __init__(self, text_blocks):
        self.content = [
            types.SimpleNamespace(type="text", text=t) for t in text_blocks
        ]


class _FakeAnthropicClient:
    def __init__(self, timeout=None):
        self.timeout = timeout
        self.last_create_kwargs = None
        self.messages = types.SimpleNamespace(create=self._create)

    def _create(self, **kwargs):
        self.last_create_kwargs = kwargs
        return _FakeAnthropicResponse(["fake ", "anthropic reply"])


@pytest.fixture
def fake_anthropic_module(monkeypatch):
    created_clients = []

    def fake_Anthropic(timeout=None):
        client = _FakeAnthropicClient(timeout=timeout)
        created_clients.append(client)
        return client

    fake_module = types.SimpleNamespace(Anthropic=fake_Anthropic)
    monkeypatch.setitem(sys.modules, "anthropic", fake_module)
    return created_clients


def test_anthropic_call_pulls_system_out_of_message_list(fake_anthropic_module):
    llm_call = make_anthropic_call(model="claude-sonnet-5", max_tokens=500)
    messages = [
        {"role": "system", "content": "You are helpful."},
        {"role": "user", "content": "hi"},
        {"role": "assistant", "content": "hello"},
    ]
    llm_call(messages)

    client = fake_anthropic_module[0]
    kwargs = client.last_create_kwargs
    assert kwargs["system"] == "You are helpful."
    assert kwargs["model"] == "claude-sonnet-5"
    assert kwargs["max_tokens"] == 500
    # The system message must not also appear in `messages`, or the
    # Anthropic API's strict user/assistant alternation requirement
    # (see agent.py's module docstring) would be violated.
    roles_sent = [m["role"] for m in kwargs["messages"]]
    assert "system" not in roles_sent
    assert roles_sent == ["user", "assistant"]


def test_anthropic_call_concatenates_text_blocks(fake_anthropic_module):
    llm_call = make_anthropic_call()
    result = llm_call([{"role": "user", "content": "hi"}])
    assert result == "fake anthropic reply"


def test_anthropic_call_defaults_to_a_bounded_timeout(fake_anthropic_module):
    make_anthropic_call()
    client = fake_anthropic_module[0]
    assert client.timeout == 30.0


def test_anthropic_call_with_no_system_message_passes_none(fake_anthropic_module):
    # Defensive case: run_agent always includes a system message today,
    # but the adapter itself should degrade gracefully (system=None)
    # rather than raising, if it's ever called without one.
    llm_call = make_anthropic_call()
    llm_call([{"role": "user", "content": "hi"}])
    client = fake_anthropic_module[0]
    assert client.last_create_kwargs["system"] is None
