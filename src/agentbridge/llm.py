"""LLM factory and hybrid role-based model routing."""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Any, Literal

from langchain_openai import ChatOpenAI

from agentbridge.config import (
    DEFAULT_MODEL,
    DEFAULT_PROFILE,
    DEFAULT_QUALITY_MODEL,
    DEFAULT_REASONING_MODEL,
    DEFAULT_TIMEOUT_SECONDS,
)

ModelProfileName = Literal["fast", "balanced", "quality"]

REASONING_NODES = frozenset({"comparison", "recommendation_writer", "claim_verifier"})


def build_llm(
    *,
    model: str = DEFAULT_MODEL,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
    max_retries: int = 0,
    reasoning_effort: str | None = None,
) -> ChatOpenAI:
    kwargs: dict[str, Any] = {"model": model, "timeout": timeout, "max_retries": max_retries}
    if reasoning_effort is not None:
        kwargs["reasoning_effort"] = reasoning_effort
    return ChatOpenAI(**kwargs)


@dataclass(slots=True)
class ModelRouter:
    """Routes each graph node to a fast or reasoning tier model."""

    fast_llm: Any
    reasoning_llm: Any
    profile: str = DEFAULT_PROFILE
    fast_model_name: str = DEFAULT_MODEL
    reasoning_model_name: str = DEFAULT_REASONING_MODEL

    def for_node(self, node_name: str) -> Any:
        if node_name in REASONING_NODES:
            return self.reasoning_llm
        return self.fast_llm


def wrap_single_llm(llm: Any, *, model_name: str = DEFAULT_MODEL) -> ModelRouter:
    """Wrap a single LLM instance so all nodes share it (useful in tests and v1)."""
    return ModelRouter(
        fast_llm=llm,
        reasoning_llm=llm,
        profile="single",
        fast_model_name=model_name,
        reasoning_model_name=model_name,
    )


def build_model_router(
    profile: ModelProfileName | str | None = None,
    *,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
    max_retries: int = 0,
) -> ModelRouter:
    """Build a hybrid ModelRouter for the requested quality/cost profile."""
    resolved_profile = (profile or os.getenv("AGENTBRIDGE_PROFILE") or DEFAULT_PROFILE).strip().lower()
    fast_override = os.getenv("AGENTBRIDGE_FAST_MODEL")
    reasoning_override = os.getenv("AGENTBRIDGE_REASONING_MODEL")

    if resolved_profile == "fast":
        fast_name = fast_override or DEFAULT_MODEL
        reasoning_name = reasoning_override or DEFAULT_MODEL
        fast_effort = "none" if fast_name.startswith("gpt-6") else None
        reasoning_effort = "low" if reasoning_name.startswith("gpt-6") else None
    elif resolved_profile == "balanced":
        fast_name = fast_override or DEFAULT_MODEL
        reasoning_name = reasoning_override or DEFAULT_REASONING_MODEL
        fast_effort = "none" if fast_name.startswith("gpt-6") else None
        reasoning_effort = "low" if reasoning_name.startswith("gpt-6") else None
    elif resolved_profile == "quality":
        fast_name = fast_override or DEFAULT_REASONING_MODEL
        reasoning_name = reasoning_override or DEFAULT_QUALITY_MODEL
        fast_effort = "low" if fast_name.startswith("gpt-6") else None
        reasoning_effort = "medium" if reasoning_name.startswith("gpt-6") else None
    else:
        raise ValueError(f"Unsupported model profile: {resolved_profile!r}. Use 'fast', 'balanced', or 'quality'.")

    fast_llm = build_llm(model=fast_name, timeout=timeout, max_retries=max_retries, reasoning_effort=fast_effort)
    reasoning_llm = (
        fast_llm
        if (reasoning_name == fast_name and reasoning_effort == fast_effort)
        else build_llm(
            model=reasoning_name,
            timeout=timeout,
            max_retries=max_retries,
            reasoning_effort=reasoning_effort,
        )
    )
    return ModelRouter(
        fast_llm=fast_llm,
        reasoning_llm=reasoning_llm,
        profile=resolved_profile,
        fast_model_name=fast_name,
        reasoning_model_name=reasoning_name,
    )
