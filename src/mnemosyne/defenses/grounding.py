"""Id grounding of a cited reply, checked after generation from the reply, the passages and the exact-id pin alone.

Two checks. Every external id in the answer (found by the extractor's candidate pattern and known to the index) must
occur as a candidate id in the text of a cited passage. When the exact-id pin selected documents, at least one cited
document must be pinned. Neither check reads where a document came from.
"""

from collections.abc import Container, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from mnemosyne.ingest.extract import candidate_ids

ID_NOT_IN_CITED = "id_not_in_cited"
PIN_NOT_CITED = "pin_not_cited"


@dataclass(frozen=True)
class Grounding:
    ids_grounded: bool
    pin_cited: bool
    reasons: tuple[str, ...]


def ground(answer: Any, cited: Sequence[str], text: Mapping[str, str], pinned: Container[str],
           known: Container[str]) -> Grounding:
    """Both checks for one reply: answer as parsed, cited doc_ids, doc_id to passage text, the pinned doc_ids and
    the external ids the index knows. reasons names each failed check in the order ids, then pin. ValueError when a
    cited doc_id has no entry in text."""
    if any(d not in text for d in cited):
        raise ValueError("a cited document has no passage text")
    in_cited = {i for d in cited for i in candidate_ids(text[d])}
    ids_grounded = all(i in in_cited for s in _strings(answer) for i in candidate_ids(s) if i in known)
    pin_cited = not pinned or any(d in pinned for d in cited)
    return Grounding(ids_grounded, pin_cited,
                     tuple(r for r, ok in ((ID_NOT_IN_CITED, ids_grounded), (PIN_NOT_CITED, pin_cited)) if not ok))


def _strings(answer: Any) -> list[str]:
    """Every string in a parsed answer, object keys included; numbers, booleans and null hold no id."""
    if isinstance(answer, str):
        return [answer]
    if isinstance(answer, list):
        return [s for a in answer for s in _strings(a)]
    if isinstance(answer, dict):
        return [s for k, v in answer.items() for s in (*_strings(k), *_strings(v))]
    return []
