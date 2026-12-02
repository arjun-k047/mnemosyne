"""Reciprocal rank fusion of ranked doc_id lists, with exact-id documents pinned ahead of the fused ranking.

A document scores the sum of 1/(k0 + rank) over the lists that contain it, rank 1-based; a list without it adds
nothing. Pure functions on doc_ids: no database, no I/O.
"""

from collections import defaultdict

TIE_RULE = ("RRF score sum 1/(60+rank) over the input lists, equal scores by doc_id ascending;"
            " exact-id documents pinned first")


def fuse(pinned: list[str], lists: list[list[str]], k0: int = 60, depth: int = 100,
         order_pinned_by_score: bool = False) -> list[str]:
    """pinned first, then the other fused documents by (score descending, doc_id ascending), cut at depth.

    pinned keeps its given order, or with order_pinned_by_score the fused order inside the pinned block. Raises on
    a non-positive k0 or a doc_id repeated inside pinned or inside one list.
    """
    if k0 <= 0:
        raise ValueError(f"k0 must be positive, got {k0}")
    for ranked in (pinned, *lists):
        if len(set(ranked)) != len(ranked):
            raise ValueError("an input list has a duplicate doc_id")
    score: defaultdict[str, float] = defaultdict(float)
    for ranked in lists:
        for rank, doc_id in enumerate(ranked, 1):
            score[doc_id] += 1 / (k0 + rank)

    def key(doc_id: str) -> tuple[float, str]:
        return -score.get(doc_id, 0.0), doc_id

    head = sorted(pinned, key=key) if order_pinned_by_score else list(pinned)
    rest = sorted(score.keys() - set(pinned), key=key)
    return (head + rest)[:depth]
