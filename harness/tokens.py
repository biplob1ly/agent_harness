"""Token accounting. A heuristic (~4 chars/token) keeps the harness dependency-free.

Trade-off: heuristics drift 10-30% from real tokenizers, so budgets keep a safety
margin. In production, swap in the provider's count-tokens endpoint; the rest of
the harness only calls `count_tokens`."""


def count_tokens(text: str) -> int:
    """Estimate tokens as ceil(chars / 4); empty text is 0, anything else at least 1.

    count_tokens("") -> 0    count_tokens("hello") -> 2    count_tokens("x" * 400) -> 100
    """
    # (len + 3) // 4 is integer ceil(len / 4): 4 chars -> 1, 5 chars -> 2, 8 chars -> 2, 9 chars -> 3.
    # English averages ~4 characters per token, hence the divisor. max(1, ...) keeps non-empty text >= 1.
    return 0 if not text else max(1, (len(text) + 3) // 4)
