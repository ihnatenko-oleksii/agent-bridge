import pytest

from agentbridge import llm
from agentbridge.config import DEFAULT_MODEL, DEFAULT_QUALITY_MODEL, DEFAULT_REASONING_MODEL


def test_build_model_router_profiles(monkeypatch):
    created: list[str] = []

    def fake_build_llm(
        *,
        model: str = DEFAULT_MODEL,
        timeout: int = 120,
        max_retries: int = 0,
        reasoning_effort: str | None = None,
    ):
        created.append(model)
        return f"LLM<{model}>"

    monkeypatch.setattr(llm, "build_llm", fake_build_llm)
    monkeypatch.delenv("AGENTBRIDGE_FAST_MODEL", raising=False)
    monkeypatch.delenv("AGENTBRIDGE_REASONING_MODEL", raising=False)

    fast = llm.build_model_router("fast")
    assert fast.for_node("input_check") == f"LLM<{DEFAULT_MODEL}>"
    assert fast.for_node("comparison") == f"LLM<{DEFAULT_MODEL}>"

    balanced = llm.build_model_router("balanced")
    assert balanced.for_node("research_worker") == f"LLM<{DEFAULT_MODEL}>"
    assert balanced.for_node("comparison") == f"LLM<{DEFAULT_REASONING_MODEL}>"
    assert balanced.for_node("claim_verifier") == f"LLM<{DEFAULT_REASONING_MODEL}>"

    quality = llm.build_model_router("quality")
    assert quality.for_node("research_worker") == f"LLM<{DEFAULT_REASONING_MODEL}>"
    assert quality.for_node("recommendation_writer") == f"LLM<{DEFAULT_QUALITY_MODEL}>"


def test_build_model_router_rejects_unknown_profile():
    with pytest.raises(ValueError, match="Unsupported model profile"):
        llm.build_model_router("ultra")
