"""Token-budget-aware context windows.

estimate_tokens is an honest chars/4 estimate, NOT a tokenizer - the
harness has no tokenizer pinned, and a character-based estimate keeps
the bound conservative and deterministic. The model's real context
window (the Spark fits the full 1M) comes from
HELIX_MODEL_MAX_CONTEXT_TOKENS, defaulting to 131072.
"""
from __future__ import annotations

import os

DEFAULT_MAX_CONTEXT_TOKENS = 131072
OUTPUT_MARGIN = 0.10
FILL_RATIO = 0.90


def estimate_tokens(text: str, chars_per_token: int = 4) -> int:
    """Honest chars/4 token estimate; conservative, deterministic."""
    if not isinstance(text, str):
        raise TypeError("estimate_tokens expects a string")
    return max(1, (len(text) + chars_per_token - 1) // chars_per_token)


def _env_max() -> int:
    raw = os.environ.get("HELIX_MODEL_MAX_CONTEXT_TOKENS", "")
    try:
        value = int(raw)
        if value >= 1024:
            return value
    except ValueError:
        pass
    return DEFAULT_MAX_CONTEXT_TOKENS


class ContextBudget:
    """One window worth of tokens for a model: the context may fill to
    FILL_RATIO of the model's window (the OUTPUT_MARGIN stays reserved
    for the model's reply)."""

    def __init__(self, max_context_tokens: int | None = None,
                 output_margin: float = OUTPUT_MARGIN,
                 fill_ratio: float = FILL_RATIO):
        self.max_context_tokens = (max_context_tokens
                                   if max_context_tokens is not None
                                   else _env_max())
        self.output_margin = output_margin
        self.fill_ratio = fill_ratio

    def usable(self) -> int:
        return int(self.max_context_tokens * (1.0 - self.output_margin))

    def fill_limit(self) -> int:
        return int(self.usable() * self.fill_ratio)

    def tokens_of(self, texts) -> int:
        if isinstance(texts, str):
            texts = [texts]
        return sum(estimate_tokens(text) for text in texts)

    def fits(self, texts, limit: int | None = None) -> bool:
        return self.tokens_of(texts) <= (self.fill_limit()
                                         if limit is None else limit)

    def trim(self, texts, limit: int | None = None) -> list:
        """Drop the oldest items until the rest fits at the fill limit (O(N))."""
        items = list(texts)
        budget = self.fill_limit() if limit is None else limit
        if not items or budget <= 0:
            return []
        total = 0
        keep_from = len(items)
        for index in range(len(items) - 1, -1, -1):
            cost = estimate_tokens(items[index])
            if total + cost > budget:
                break
            total += cost
            keep_from = index
        return items[keep_from:]
