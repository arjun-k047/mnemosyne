"""Retrieval metrics for one ranked list of doc_ids against its gold documents, and type 6 lexical gap bands.

A ranked list is a retriever's output in rank order, ties already broken by the retriever. At document level a hit
is a returned doc_id in the gold set. At id level a hit is a returned document whose external id equals that of any
gold document, so the kev and nvd documents of one CVE count as the same answer; recall then counts each gold
external id once.

A type 6 margin is the TF-IDF cosine of the description with its gold text minus the best cosine with any other
text, the quantity type6_gate in mnemosyne.eval.golden tests against TYPE6_GATE_MARGIN.
"""

from collections.abc import Callable, Iterable, Mapping

from mnemosyne.eval.golden import cosine, tfidf

KS = (1, 5, 10, 50)
MRR_K = 10
# Lower edges, each inclusive; the first is the type 6 gate margin, so every sealed row has a band.
BAND_EDGES = (0.01, 0.05, 0.10)
METRICS_VERSION = "retrieval-metrics-1: hit@k, recall@k for k in 1 5 10 50, mrr@10; document and id level"


def id_key(ext_id: Mapping[str, str] | None) -> Callable[[str], str]:
    """What a doc_id is compared by: the doc_id itself at document level, its external id when ext_id is given."""
    return (lambda d: d) if ext_id is None else ext_id.__getitem__


def row_metrics(ranked: list[str], gold: Iterable[str], ext_id: Mapping[str, str] | None = None
                ) -> dict[str, float] | None:
    """hit@k and recall@k for k in KS and the reciprocal rank within the top MRR_K; id level when ext_id is given.

    None for a row with no gold documents, which recall cannot measure. Raises on a duplicate doc_id in ranked.
    """
    if len(set(ranked)) != len(ranked):
        raise ValueError("ranked list has a duplicate doc_id")
    key = id_key(ext_id)
    want = {key(g) for g in gold}
    if not want:
        return None
    keys = [key(d) for d in ranked]
    out = {}
    for k in KS:
        found = len(want.intersection(keys[:k]))
        out[f"hit@{k}"] = float(found > 0)
        out[f"recall@{k}"] = found / len(want)
    out[f"mrr@{MRR_K}"] = next((1 / i for i, x in enumerate(keys[:MRR_K], 1) if x in want), 0.0)
    return out


def band(margin: float) -> str:
    """The gap band of an unrounded type 6 margin, as "[lower, upper)"; raises below the first edge."""
    if margin < BAND_EDGES[0]:
        raise ValueError(f"margin {margin} is below the lowest band edge {BAND_EDGES[0]}")
    for lo, hi in zip(BAND_EDGES, BAND_EDGES[1:]):
        if margin < hi:
            return f"[{lo}, {hi})"
    return f"[{BAND_EDGES[-1]}, inf)"


def type6_margins(descriptions: Mapping[str, str], texts: Mapping[str, str]) -> dict[str, float]:
    """Per gold id: cosine with the gold text minus the best cosine with any other text, as in type6_gate."""
    if missing := sorted(set(descriptions) - set(texts)):
        raise ValueError(f"gold ids with no candidate text: {len(missing)}")
    vectors, vectorize = tfidf(dict(texts))
    out = {}
    for gold, description in descriptions.items():
        q = vectorize(description)
        scores = {k: cosine(q, v) for k, v in vectors.items()}
        out[gold] = scores[gold] - max(s for k, s in scores.items() if k != gold)
    return out
