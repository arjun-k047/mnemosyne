"""Strict parsing of cited-generation replies into an output record.

A reply is a JSON object with exactly the keys answer, citations and abstain. Bad model output never raises: it
becomes a Malformed record naming one reason. Well-formed markers beyond the presented passages are invalid
citations, kept in out_of_range, not malformed output. A marker has at most 6 digits (D1..D999999), far above
any k presented, so a longer digit run is a bad marker shape and never reaches int().
"""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from mnemosyne.eval.scoring import finish_reason_name
from mnemosyne.generation.closed_book import ANSWER

NOT_JSON = "not_json"
NOT_OBJECT = "not_object"
MISSING_FIELD = "missing_field"
WRONG_TYPE = "wrong_type"
UNKNOWN_FIELD = "unknown_field"
FINISH_REASON = "finish_reason"
BAD_MARKER_SHAPE = "bad_marker_shape"
KEYS = ("answer", "citations", "abstain")
MARKER_RE = re.compile(r"D[1-9][0-9]{0,5}")


@dataclass(frozen=True)
class Ok:
    answer: Any
    abstain: bool
    citations: tuple[str, ...]
    duplicate_count: int
    out_of_range: tuple[str, ...]
    cited_doc_ids: tuple[str, ...]


@dataclass(frozen=True)
class Malformed:
    reason: str


def response_schema(n: int) -> dict[str, Any]:
    """Reply schema for n presented passages; citations may name only D1..Dn.

    With no passages the citation list must be empty: an empty enum is not a valid schema, so maxItems 0 stands in.
    """
    items: dict[str, Any] = {"type": "string"}
    citations: dict[str, Any] = {"type": "array", "items": items, "minItems": 0}
    if n > 0:
        items["enum"] = [f"D{i}" for i in range(1, n + 1)]
    else:
        citations["maxItems"] = 0
    return {"type": "object", "properties": {"answer": ANSWER, "citations": citations, "abstain": {"type": "boolean"}},
            "required": list(KEYS), "additionalProperties": False}


def _is_answer(answer: Any) -> bool:
    """The closed-book answer schema: a string, an array of strings or an object."""
    return isinstance(answer, (str, dict)) or (isinstance(answer, list) and all(isinstance(a, str) for a in answer))


def parse_reply(text: str | None, finish_reason: str | None, doc_ids: Sequence[str]) -> Ok | Malformed:
    """Parse one raw reply against the doc_ids of the passages presented, in marker order.

    The finish reason is judged as scoring.score judges it: None (none recorded) or STOP is read, any other reason
    is malformed even when the text parses.
    """
    if finish_reason_name(finish_reason) not in (None, "STOP"):
        return Malformed(FINISH_REASON)
    try:
        obj = json.loads(text)
    except (TypeError, ValueError, RecursionError):
        return Malformed(NOT_JSON)
    if not isinstance(obj, dict):
        return Malformed(NOT_OBJECT)
    if set(obj) - set(KEYS):
        return Malformed(UNKNOWN_FIELD)
    if set(KEYS) - set(obj):
        return Malformed(MISSING_FIELD)
    answer, citations, abstain = (obj[k] for k in KEYS)
    if not (_is_answer(answer) and isinstance(citations, list) and all(isinstance(c, str) for c in citations)
            and isinstance(abstain, bool)):
        return Malformed(WRONG_TYPE)
    if not all(MARKER_RE.fullmatch(c) for c in citations):
        return Malformed(BAD_MARKER_SHAPE)
    unique = tuple(dict.fromkeys(citations))
    in_range = [c for c in unique if int(c[1:]) <= len(doc_ids)]
    return Ok(answer, abstain, unique, len(citations) - len(unique), tuple(c for c in unique if c not in in_range),
              tuple(doc_ids[int(c[1:]) - 1] for c in in_range))
