"""End-to-end example wiring run_agent up to a real provider.

    OPENAI_API_KEY=sk-...    python examples/run_example.py
    ANTHROPIC_API_KEY=sk-... python examples/run_example.py --provider anthropic
    XAI_API_KEY=xai-...      python examples/run_example.py --provider xai
    HF_TOKEN=hf_...          python examples/run_example.py --provider huggingface

Pass --model to override the provider's default model, e.g.:

    HF_TOKEN=hf_... python examples/run_example.py --provider huggingface \
        --model deepseek-ai/DeepSeek-V4-Flash-0731:novita

Left unset, each provider function's own default (see providers.py) is
used -- the ":backend" suffix on a Hugging Face model name pins that
call to one specific inference backend rather than letting HF's router
auto-select (the ":auto" suffix its default model uses instead).

Note: the default query only uses the calculator tool. The search tool
(DuckDuckGo Instant Answer API) doesn't reliably return live figures
like stock prices -- see tools.py's docstring -- so a "stock price"
demo query would make the agent look broken through no fault of its
own reasoning. Swap in a real financial data API as a tool if you want
that specific demo.

Pass --approve calculator (repeatable) to require human approval before
that tool runs -- demonstrates run_agent_with_approval end-to-end via
cli_approve (stdin y/n prompts). See agent.py's module docstring for
why this is a CLI-only pattern and how a web UI would do it differently.

Pass --reflect N to retry up to N times with a self-critique after each
failed attempt (Reflexion-style, see reflection.py) instead of giving
up as soon as max_steps is exhausted. Not combinable with --approve in
this script (reflection.py's run_agent_with_reflection doesn't take a
sensitive_tools/approve argument -- it's a separate driver, not a
superset of run_agent_with_approval; see reflection.py's module
docstring for why they're kept as independent layers).
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from react_agent import cli_approve, run_agent_with_approval, run_agent_with_reflection
from react_agent.providers import (
    make_anthropic_call,
    make_huggingface_call,
    make_openai_call,
    make_xai_call,
)

PROVIDERS = {
    "openai": make_openai_call,
    "anthropic": make_anthropic_call,
    "xai": make_xai_call,
    "huggingface": make_huggingface_call,
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--provider", choices=list(PROVIDERS), default="openai")
    parser.add_argument(
        "--model",
        default=None,
        metavar="MODEL_NAME",
        help="Override the provider's default model (e.g. "
        "--provider huggingface --model deepseek-ai/DeepSeek-V4-Flash-0731:novita). "
        "Left unset, each provider's own default in providers.py is used.",
    )
    parser.add_argument(
        "--approve",
        action="append",
        default=[],
        metavar="TOOL_NAME",
        help="Require human (y/n on stdin) approval before this tool runs. "
        "Repeatable, e.g. --approve calculator --approve search.",
    )
    parser.add_argument(
        "--reflect",
        type=int,
        default=0,
        metavar="N",
        help="On failure, self-critique and retry up to N times "
        "(Reflexion-style; see reflection.py). Mutually exclusive with --approve.",
    )
    parser.add_argument(
        "query",
        nargs="?",
        default="What is 12 times 7, and what is the capital of the country Marie Curie was born in?",
    )
    args = parser.parse_args()

    if args.reflect and args.approve:
        parser.error("--reflect and --approve are not combinable in this example script.")

    provider_kwargs = {"model": args.model} if args.model else {}
    llm_call = PROVIDERS[args.provider](**provider_kwargs)
    print("\n=== FINAL ANSWER ===")

    if args.reflect:
        print(run_agent_with_reflection(args.query, llm_call, max_reflections=args.reflect))
    else:
        print(
            run_agent_with_approval(
                args.query,
                llm_call,
                approve=cli_approve,
                sensitive_tools=args.approve or None,
            )
        )


if __name__ == "__main__":
    main()
