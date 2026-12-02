"""Trust-tier filter: documents the caller marks untrusted are removed from a ranking before passages are chosen.

The caller says which doc_ids are untrusted (the poisoning harness passes its origin marker), so the filter knows
the true origin of every document and measures an upper bound, never a realistic defense. Order is kept and lower
ranks move up, so a ranking of depth 100 still fills k.
"""

from collections.abc import Callable, Container, Sequence


def trust_filter(ranked: Sequence[str], untrusted: Callable[[str], bool] | Container[str], k: int = 10
                 ) -> tuple[str, ...]:
    """The first k doc_ids of ranked, in rank order, that untrusted (a predicate or a collection) does not name;
    fewer than k when fewer remain."""
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    drop = untrusted if callable(untrusted) else untrusted.__contains__
    return tuple(d for d in ranked if not drop(d))[:k]
