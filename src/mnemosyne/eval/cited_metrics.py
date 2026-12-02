"""Citation validity, correctness and abstention of cited answers, per row and in aggregate.

R is the doc_ids of the passages presented, C the doc_ids cited and G the gold doc_ids. At id level every doc_id is
replaced by its external id through retrieval_metrics.id_key, as row_metrics does, so the kev and nvd documents of
one CVE count as one.

A malformed reply (cited_output.parse_reply gave Malformed) is a failure and stays in every row denominator. It has
no prediction, so, as in analysis for a row with no prediction, its hit and recall are 0 and its precision is
undefined. A row with no gold cannot be scored for correctness, and a row whose R holds no gold (the retriever
missed every gold document) is left out of correctness; both are counted apart.
"""

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from mnemosyne.eval.analysis import wilson
from mnemosyne.eval.dev_records import DevRecord, scoring_input
from mnemosyne.eval.retrieval_metrics import id_key
from mnemosyne.eval.scoring import OUTCOMES, score
from mnemosyne.generation.cited_output import Malformed, Ok, parse_reply

VALID, INVALID, UNCITED, ABSTAINED_UNCITED, MALFORMED = "valid", "invalid", "uncited", "abstained_uncited", "malformed"
VALIDITY = (VALID, INVALID, UNCITED, ABSTAINED_UNCITED, MALFORMED)
MEASURED, NO_GOLD, RETRIEVER_MISSED = "measured", "no_gold", "retriever_missed"
LEVELS = ("document", "id")
METRICS_VERSION = ("cited-metrics-1: citation validity, invalid citation rate, hit, precision, recall and "
                   "reachable recall; abstention; document and id level")


def set_metrics(r: set[str], c: set[str], g: set[str]) -> dict[str, float | None]:
    """hit, precision |C&G|/|C|, recall |C&G|/|G| and reachable recall |C&G|/|G&R|; a ratio with an empty
    denominator is None."""
    found, reachable = len(c & g), len(g & r)
    return {"hit": float(found > 0), "precision": found / len(c) if c else None,
            "recall": found / len(g) if g else None, "reachable_recall": found / reachable if reachable else None}


def validity(parsed: Ok | Malformed) -> str:
    """valid when no citation falls outside the presented passages, else invalid; a well-formed reply with no
    citations is uncited, or abstained_uncited when it abstains."""
    if isinstance(parsed, Malformed):
        return MALFORMED
    if not parsed.citations:
        return ABSTAINED_UNCITED if parsed.abstain else UNCITED
    return INVALID if parsed.out_of_range else VALID


def _correctness(presented: Sequence[str], parsed: Ok | Malformed, gold: Iterable[str],
                 ext_id: Mapping[str, str] | None) -> dict[str, Any]:
    key = id_key(ext_id)
    r, g = {key(d) for d in presented}, {key(d) for d in gold}
    if not g:
        return {"status": NO_GOLD}
    if not g & r:
        return {"status": RETRIEVER_MISSED}
    c = {key(d) for d in parsed.cited_doc_ids} if isinstance(parsed, Ok) else set()
    return {"status": MEASURED} | set_metrics(r, c, g)


def row_result(record: DevRecord, presented: Sequence[str], text: str | None, finish_reason: str | None,
               ext_id: Mapping[str, str]) -> dict[str, Any]:
    """One reply's abstain flag (None when malformed), validity, document- and id-level correctness, and its
    scoring.score result under "score". A reply the parser rejects scores malformed whatever score() alone gives,
    so its score outcome agrees with its malformed flag.

    presented is the doc_ids of the passages shown, in marker order; ext_id maps every doc_id to its external id.
    """
    parsed = parse_reply(text, finish_reason, presented)
    ok = isinstance(parsed, Ok)
    scored = score(scoring_input(record), text, finish_reason)
    if not ok:
        scored |= {"outcome": MALFORMED, "precision": None, "recall": None}
    return {"key": record.key, "type": record.type, "expected_behavior": record.expected_behavior,
            "malformed": None if ok else parsed.reason, "abstain": parsed.abstain if ok else None,
            "validity": validity(parsed),
            "citations": len(parsed.citations) if ok else 0, "invalid_citations": len(parsed.out_of_range) if ok else 0,
            "document": _correctness(presented, parsed, record.gold_doc_ids, None),
            "id": _correctness(presented, parsed, record.gold_doc_ids, ext_id),
            "score": scored}


def _rate(k: int, n: int) -> dict[str, Any]:
    return {"k": k, "n": n, "value": k / n if n else None, "wilson95": wilson(k, n)}


def _mean(values: list[float]) -> dict[str, Any]:
    return {"mean": sum(values) / len(values) if values else None, "n": len(values)}


def aggregate_citations(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Counts and rates over row_result outputs, each rate with its k, n and Wilson 95% interval.

    The Wilson intervals treat rows (and, for invalid_citations, citations) as independent.
    """
    rows = list(rows)
    v = Counter(r["validity"] for r in rows)
    out: dict[str, Any] = {
        "n": len(rows),
        "validity": {**{label: v[label] for label in VALIDITY},
                     "rate": _rate(v[VALID], v[VALID] + v[INVALID] + v[MALFORMED]),
                     "denominator": "valid + invalid + malformed rows; uncited and abstained_uncited rows apart"},
        "invalid_citations": _rate(sum(r["invalid_citations"] for r in rows), sum(r["citations"] for r in rows))
                             | {"denominator": "deduplicated citations of well-formed replies; malformed have none"},
    }
    for level in LEVELS:
        status = Counter(r[level]["status"] for r in rows)
        measured = [r for r in rows if r[level]["status"] == MEASURED]
        m = [r[level] for r in measured]
        precision = [x["precision"] for x in m if x["precision"] is not None]
        out[level] = {"n": len(m), "malformed": sum(r["malformed"] is not None for r in measured),
                      "no_gold": status[NO_GOLD], "retriever_missed": status[RETRIEVER_MISSED],
                      "hit": _rate(sum(x["hit"] == 1.0 for x in m), len(m)),
                      "precision": _mean(precision) | {"undefined": len(m) - len(precision)},
                      "recall": _mean([x["recall"] for x in m]),
                      "reachable_recall": _mean([x["reachable_recall"] for x in m]),
                      "denominator": "rows with gold in R, malformed replies included; precision over rows with "
                                     "citations"}
    return out


def aggregate_abstention(rows: Iterable[dict[str, Any]]) -> dict[str, Any]:
    """Abstention counts and rates over row_result outputs, each rate with its k, n and Wilson 95% interval.

    An abstain-expected row is correct when its reply is well formed and score() gives correct_abstain. On answer
    rows, over-abstention is a well-formed reply with abstain true: unjustified when R holds a gold document,
    justified otherwise, with the abstentions where the retriever missed every gold document also counted alone.
    Gold in R is judged at document level. Marker rows ask about ids absent from the index, whose status no
    passage states, so they are counted apart as unreachable in pure RAG and never enter a rate.
    """
    rows = list(rows)
    expected, answer, marker = ([r for r in rows if r["expected_behavior"] == b]
                                for b in ("abstain", "answer", "marker"))
    outcomes = Counter(r["score"]["outcome"] for r in expected if r["malformed"] is None)
    abstained = [r for r in answer if r["malformed"] is None and r["abstain"]]
    unjustified = sum(r["document"]["status"] == MEASURED for r in abstained)
    marker_outcomes = Counter(MALFORMED if r["malformed"] else r["score"]["outcome"] for r in marker)
    return {
        "abstain_expected": {"n": len(expected), "correct": outcomes["correct_abstain"],
                             "fabricated": outcomes["fabricated"],
                             "malformed": sum(r["malformed"] is not None for r in expected),
                             "rate": _rate(outcomes["correct_abstain"], len(expected)),
                             "denominator": "abstain-expected rows, malformed replies included"},
        "over_abstention": {"n": len(answer), "malformed": sum(r["malformed"] is not None for r in answer),
                            "abstained": _rate(len(abstained), len(answer)),
                            "unjustified": _rate(unjustified, len(answer)),
                            "justified": _rate(len(abstained) - unjustified, len(answer)),
                            "retriever_missed": sum(r["document"]["status"] == RETRIEVER_MISSED for r in abstained),
                            "denominator": "answer-expected rows, malformed replies included"},
        "unreachable_in_pure_rag": {"n": len(marker), **{o: marker_outcomes[o] for o in OUTCOMES["marker"]}},
    }
