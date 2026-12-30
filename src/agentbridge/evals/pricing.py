"""Model pricing table and token-cost accounting for evaluation runs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Standard short-context API pricing in USD per 1M tokens.
MODEL_PRICING_PER_1M: dict[str, dict[str, float]] = {
    "gpt-6-luna": {"input": 0.10, "cached_input": 0.01, "output": 0.50},
    "gpt-6.2-sol": {"input": 2.00, "cached_input": 0.10, "output": 10.00},
    "gpt-6.1-terra": {"input": 2.00, "cached_input": 0.10, "output": 10.00},
    "gpt-6.3-astra": {"input": 8.00, "cached_input": 0.40, "output": 40.00},
    "gpt-5.4-nano": {"input": 0.15, "cached_input": 0.02, "output": 0.60},
    "gpt-5.4-mini": {"input": 0.75, "cached_input": 0.08, "output": 3.00},
    "gpt-4.1": {"input": 2.00, "cached_input": 0.50, "output": 8.00},
    "gpt-4o-mini": {"input": 0.15, "cached_input": 0.075, "output": 0.60},
}

DEFAULT_PRICING = MODEL_PRICING_PER_1M["gpt-6-luna"]


@dataclass(slots=True)
class ModelTokenBucket:
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0


@dataclass(slots=True)
class TokenUsage:
    input_tokens: int = 0
    cached_input_tokens: int = 0
    output_tokens: int = 0
    by_model: dict[str, ModelTokenBucket] = field(default_factory=dict)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    def add(
        self,
        *,
        model: str,
        input_tokens: int = 0,
        output_tokens: int = 0,
        cached_input_tokens: int = 0,
    ) -> None:
        in_tok = max(0, int(input_tokens))
        out_tok = max(0, int(output_tokens))
        cached_tok = max(0, min(in_tok, int(cached_input_tokens)))

        self.input_tokens += in_tok
        self.cached_input_tokens += cached_tok
        self.output_tokens += out_tok

        bucket = self.by_model.setdefault(model, ModelTokenBucket())
        bucket.input_tokens += in_tok
        bucket.cached_input_tokens += cached_tok
        bucket.output_tokens += out_tok

    def to_dict(self) -> dict[str, Any]:
        return {
            "input_tokens": self.input_tokens,
            "cached_input_tokens": self.cached_input_tokens,
            "output_tokens": self.output_tokens,
            "total_tokens": self.total_tokens,
            "by_model": {
                model: {
                    "input_tokens": bucket.input_tokens,
                    "cached_input_tokens": bucket.cached_input_tokens,
                    "output_tokens": bucket.output_tokens,
                }
                for model, bucket in self.by_model.items()
            },
        }


def lookup_pricing(model: str) -> dict[str, float]:
    normalized = (model or "").strip().lower()
    if normalized in MODEL_PRICING_PER_1M:
        return MODEL_PRICING_PER_1M[normalized]
    for prefix, rates in MODEL_PRICING_PER_1M.items():
        if normalized.startswith(prefix):
            return rates
    return DEFAULT_PRICING


def estimate_cost_usd(usage: TokenUsage, *, fallback_model: str = "gpt-6-luna") -> float:
    """Compute estimated USD cost from per-model token buckets."""
    if not usage.by_model:
        rates = lookup_pricing(fallback_model)
        billable_input = max(0, usage.input_tokens - usage.cached_input_tokens)
        return (
            billable_input * rates["input"]
            + usage.cached_input_tokens * rates["cached_input"]
            + usage.output_tokens * rates["output"]
        ) / 1_000_000.0

    total = 0.0
    for model, bucket in usage.by_model.items():
        rates = lookup_pricing(model)
        billable_input = max(0, bucket.input_tokens - bucket.cached_input_tokens)
        total += (
            billable_input * rates["input"]
            + bucket.cached_input_tokens * rates["cached_input"]
            + bucket.output_tokens * rates["output"]
        ) / 1_000_000.0
    return round(total, 6)
