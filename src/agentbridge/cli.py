"""CLI entry point."""

from __future__ import annotations

import argparse
from collections.abc import Callable
from typing import Literal
from uuid import uuid4

from agentbridge.config import DEFAULT_GRAPH_VERSION, DEFAULT_PROFILE
from agentbridge.graph.runtime import (
    format_response,
    get_pending_interrupt,
    resume_recommendation,
    run_recommendation,
)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Run AgentBridge from the command line.")
    parser.add_argument("question", help="Framework-selection question to evaluate.")
    parser.add_argument("--thread-id", dest="thread_id", default=None, help="Optional LangGraph thread id.")
    parser.add_argument(
        "--doc",
        dest="docs",
        action="append",
        default=[],
        help="Path to a client architecture document (.md, .txt, .pdf). May be repeated.",
    )
    parser.add_argument(
        "--profile",
        choices=["fast", "balanced", "quality"],
        default=DEFAULT_PROFILE,
        help="Hybrid model routing profile (default: fast).",
    )
    parser.add_argument(
        "--version",
        choices=["v1", "v2"],
        default=DEFAULT_GRAPH_VERSION,
        help="Graph architecture version (default: v2).",
    )
    parser.add_argument(
        "--require-langsmith",
        action="store_true",
        help="Require LangSmith tracing configuration (optional by default).",
    )
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="Print clarification requests without waiting for terminal input.",
    )
    return parser


def run_cli_session(
    question: str,
    *,
    thread_id: str | None = None,
    docs: list[str] | None = None,
    profile: str = DEFAULT_PROFILE,
    version: Literal["v1", "v2"] = DEFAULT_GRAPH_VERSION,
    require_langsmith: bool = False,
    interactive: bool = True,
    input_fn: Callable[[str], str] | None = None,
    output_fn: Callable[[str], None] | None = None,
) -> str:
    """Run a recommendation and optionally answer checkpointed clarifications."""
    input_fn = input_fn or input
    output_fn = output_fn or print
    session_thread_id = thread_id or f"agentbridge-cli-{uuid4().hex}"
    run_kwargs: dict[str, object] = {
        "thread_id": session_thread_id,
        "require_langsmith": require_langsmith,
    }
    if docs:
        run_kwargs["uploaded_document_ids"] = docs
    if profile != DEFAULT_PROFILE:
        run_kwargs["profile"] = profile
    if version != DEFAULT_GRAPH_VERSION:
        run_kwargs["version"] = version

    result = run_recommendation(question, **run_kwargs)

    resume_kwargs: dict[str, object] = {
        "thread_id": session_thread_id,
        "require_langsmith": require_langsmith,
    }
    if profile != DEFAULT_PROFILE:
        resume_kwargs["profile"] = profile
    if version != DEFAULT_GRAPH_VERSION:
        resume_kwargs["version"] = version

    while interactive and get_pending_interrupt(result):
        output_fn(format_response(result))
        answer = input_fn("Clarification: ")
        if not answer.strip():
            raise RuntimeError("Clarification answer cannot be empty.")
        result = resume_recommendation(answer, **resume_kwargs)

    return format_response(result)


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    try:
        response = run_cli_session(
            args.question,
            thread_id=args.thread_id,
            docs=args.docs,
            profile=args.profile,
            version=args.version,
            require_langsmith=args.require_langsmith,
            interactive=not args.non_interactive,
        )
    except (RuntimeError, EOFError) as exc:
        parser.error(str(exc))
    print(response)


if __name__ == "__main__":
    main()
