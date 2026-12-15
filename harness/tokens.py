"""Token accounting. A heuristic (~4 chars/token) keeps the harness dependency-free.

Trade-off: heuristics drift 10-30% from real tokenizers, so budgets keep a safety
margin. In production, swap in the provider's count-tokens endpoint; the rest of
the harness only calls `count_tokens`."""


def count_tokens(text: str) -> int:
    return 0 if not text else max(1, (len(text) + 3) // 4)
