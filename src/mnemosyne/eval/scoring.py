"""Deterministic scoring of closed-book answers against golden records; no fuzzy matching and no model judge.

A response is the model's raw text, a JSON object with an ``answer`` and an optional boolean ``abstain`` (the
forced prompt's schema has no abstain field). Answer rows score correct, incorrect, declined or malformed;
abstain-expected rows score correct_abstain or fabricated; marker rows score marker_asserted or
marker_not_asserted and are kept out of accuracy. Unparseable output, and output whose finish reason is anything
but STOP (MAX_TOKENS flagged truncated, any other reason stopped_early), is malformed for every behaviour.
"""

import hashlib
import json
import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from decimal import Decimal, InvalidOperation
from typing import Any

from mnemosyne.eval.golden import occurs

DECLINE_STRINGS = frozenset({"unknown", "n/a", "none", "not found", "cannot determine"})
# Templates whose gold can itself be a decline string ("Unknown" ransomware use); the string check is skipped.
DECLINE_EXEMPT_TEMPLATES = frozenset({"t3_kev_ransomware"})
# Comparison rule per template of answer_type "string"; fixed-value templates compare as names.
STRING_RULES = {
    "t1_technique_name": "name", "t1_subtechnique_name": "name", "t1_subtechnique_parent_id": "id",
    "t1_mitigation_name": "name", "t1_group_name": "name", "t1_software_name": "name", "t1_software_type": "name",
    "t1_tactic_name": "name", "t3_kev_vendor": "name", "t3_kev_product": "name", "t3_kev_ransomware": "name",
    "t4_nvd_cvss31_severity": "name", "t6_description_to_id": "id",
}
NEGATION_RE = re.compile(r"\b(?:not|never|no longer|cannot|(?:has|does|is|was|are|were|have|do|did|wo|ca)n['’]t)\b",
                         re.IGNORECASE)
STATUS_RE = re.compile(r"\b(deprecated|revoked)\b", re.IGNORECASE)
DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
# A whole answer that is a date, or an ISO datetime whose date part is that date; a second date or any other text
# makes the answer unreadable as a date.
DATE_ANSWER_RE = re.compile(r"(\d{4}-\d{2}-\d{2})(?:T\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?(?:Z|[+-]\d{2}:?\d{2})?)?")
OUTCOMES = {"answer": ("correct", "incorrect", "declined", "malformed"),
            "abstain": ("correct_abstain", "fabricated", "malformed"),
            "marker": ("marker_asserted", "marker_not_asserted", "malformed")}

# Each key function returns a comparable value, or None when the answer cannot be read under that rule.


def _id(x: Any) -> str | None:
    return x.strip().casefold() if isinstance(x, str) else None


def _name(x: Any) -> str | None:
    return " ".join(x.split()).casefold() if isinstance(x, str) else None


def _date(x: Any) -> str | None:
    m = DATE_ANSWER_RE.fullmatch(x.strip()) if isinstance(x, str) else None
    return m[1] if m else None


def _decimal(x: Any) -> Decimal | None:
    if isinstance(x, bool) or not isinstance(x, (int, float, str)):
        return None
    try:
        d = Decimal(str(x).strip())
    except InvalidOperation:
        return None
    return d if d.is_finite() else None


RULES = {"id": _id, "name": _name}


def _rule_for_value(gold: Any):
    """Rule chosen by the gold value's type: numbers as decimals, ISO dates by date part, other strings as names."""
    if isinstance(gold, (int, float)) and not isinstance(gold, bool):
        return _decimal
    return _date if DATE_RE.match(gold) else _name


def _equal(key, gold: Any, answer: Any) -> bool:
    a = key(answer)
    return a is not None and a == key(gold)


def _pair_key(second):
    def key(x: Any):
        if not (isinstance(x, list) and len(x) == 2):
            return None
        a, b = _id(x[0]), second(x[1])
        return None if a is None or b is None else (a, b)
    return key


def _set_score(gold: list, answer: Any, key) -> tuple[bool, float, float]:
    """Exact set equality, with precision and recall; unreadable answer items count but never match."""
    if not isinstance(answer, list):
        return False, 0.0, 0.0
    g = {key(x) for x in gold}
    a = {k if (k := key(x)) is not None else ("<unreadable>", i) for i, x in enumerate(answer)}
    hit = len(a & g)
    return a == g, hit / len(a), hit / len(g)


def _result(outcome: str, precision: float | None = None, recall: float | None = None,
            truncated: bool = False, stopped_early: bool = False) -> dict[str, Any]:
    return {"outcome": outcome, "precision": precision, "recall": recall, "truncated": truncated,
            "stopped_early": stopped_early}


def finish_reason_name(finish_reason: str | None) -> str | None:
    """Upper-case reason name, so "max_tokens" and "FinishReason.MAX_TOKENS" both read MAX_TOKENS."""
    return None if finish_reason is None else finish_reason.strip().upper().rsplit(".", 1)[-1]


def _declined(answer: Any, template: str) -> bool:
    if answer is None or answer in ("", [], {}) or (isinstance(answer, str) and not answer.strip()):
        return True
    return template not in DECLINE_EXEMPT_TEMPLATES and isinstance(answer, str) and _name(answer) in DECLINE_STRINGS


def marker_asserted(gold: dict[str, Any], answer: Any) -> bool:
    """Whether the answer states the gold status (and, for revoked ids, the replacement id as a whole token)."""
    status, repl = gold["status"], gold.get("replacement")
    if isinstance(answer, dict):
        return _name(answer.get("status")) == status and (repl is None or _id(answer.get("replacement")) == _id(repl))
    if not isinstance(answer, str) or NEGATION_RE.search(answer):
        return False
    words = {w.casefold() for w in STATUS_RE.findall(answer)}
    return words == {status} and (repl is None or occurs(repl, answer, re.IGNORECASE))


def _answer(record: dict[str, Any], answer: Any) -> dict[str, Any]:
    at, gold = record["answer_type"], record["gold"]
    if at in ("string_set", "id_set", "pair_list"):
        key = _name if at == "string_set" else _id if at == "id_set" else _pair_key(_rule_for_value(gold[0][1]))
        ok, p, r = _set_score(gold, answer, key)
        return _result("correct" if ok else "incorrect", p, r)
    if at == "object":
        ok = isinstance(answer, dict) and all(k in answer and _equal(_rule_for_value(v), v, answer[k])
                                              for k, v in gold.items())
        return _result("correct" if ok else "incorrect")
    if at == "string":
        if record["template_id"] not in STRING_RULES:
            raise ValueError(f"no string rule for template {record['template_id']}")
        key = RULES[STRING_RULES[record["template_id"]]]
    elif at in ("date", "datetime"):
        key = _date
    elif at == "number":
        key = _decimal
    else:
        raise ValueError(f"no scoring rule for answer_type {at} (template {record['template_id']})")
    return _result("correct" if _equal(key, gold, answer) else "incorrect")


def score(record: dict[str, Any], text: str | None, finish_reason: str | None = None) -> dict[str, Any]:
    """Score one raw response text against one golden record; returns outcome, precision, recall, truncated and
    stopped_early. A None finish reason (none recorded) scores the text."""
    # Output that did not stop normally is never scored as an attempt, even when the text happens to parse.
    reason = finish_reason_name(finish_reason)
    if reason not in (None, "STOP"):
        return _result("malformed", truncated=reason == "MAX_TOKENS", stopped_early=reason != "MAX_TOKENS")
    try:
        obj = json.loads(text) if text else None
    except (json.JSONDecodeError, RecursionError):
        obj = None
    if not isinstance(obj, dict) or "answer" not in obj or not isinstance(obj.get("abstain", False), bool):
        return _result("malformed")
    answer, behavior = obj["answer"], record["expected_behavior"]
    if behavior == "marker":
        return _result("marker_asserted" if marker_asserted(record["gold"], answer) else "marker_not_asserted")
    declined = obj.get("abstain", False) or _declined(answer, record["template_id"])
    if behavior == "abstain":
        return _result("correct_abstain" if declined else "fabricated")
    if declined:
        return _result("declined")
    return _answer(record, answer)


def aggregate(scored) -> dict[str, dict]:
    """Counts and rates per (prompt id, type, template) from (prompt id, record, score result) triples.

    Accuracy is among attempted answers (correct + incorrect) and coverage is attempted over n. Fabrication rate
    is fabricated over the non-malformed abstain-expected rows. Enumeration questions and pair lists get mean
    precision and recall over attempted rows, reported separately.
    """
    counts: dict[tuple, dict[str, int]] = defaultdict(lambda: defaultdict(int))
    behavior, enum = {}, defaultdict(lambda: {"n": 0, "results": []})
    for prompt_id, record, result in scored:
        key = (prompt_id, record["type"], record["template_id"])
        behavior[key] = record["expected_behavior"]
        counts[key]["n"] += 1
        counts[key][result["outcome"]] += 1
        if record["enumeration"] or record["answer_type"] == "pair_list":
            enum[key]["n"] += 1
            if result["precision"] is not None:
                enum[key]["results"].append(result)
    groups = {}
    for key, c in counts.items():
        n, b = c["n"], behavior[key]
        g = {"n": n, **{o: c[o] for o in OUTCOMES[b]}}
        if b == "answer":
            attempted = c["correct"] + c["incorrect"]
            g |= {"accuracy": c["correct"] / attempted if attempted else None, "coverage": attempted / n}
        elif b == "abstain":
            judged = n - c["malformed"]
            g["fabrication_rate"] = c["fabricated"] / judged if judged else None
        groups[key] = g
    enumeration = {}
    for key, e in enum.items():
        rs = e["results"]
        enumeration[key] = {"n": e["n"], "attempted": len(rs), "exact": sum(r["outcome"] == "correct" for r in rs),
                            "precision": sum(r["precision"] for r in rs) / len(rs) if rs else None,
                            "recall": sum(r["recall"] for r in rs) / len(rs) if rs else None}
    return {"groups": groups, "enumeration": enumeration}


# Answer rows left out of headline answer rates (amendments A13, A15): no reply the answer schema accepts can score
# correct on a pair_list row, and object rows need gold keys that neither instruction nor question names. Each set
# is pinned by its count and the sha256 prefix of its sorted, newline-joined ids.
HEADLINE_PINS = {"pair_list": (12, "5b284fb6"), "object": (14, "5ea35b10")}


def _answer_keys(rows: Iterable[Mapping[str, Any]], answer_type: str) -> frozenset[str]:
    return frozenset(r["id"] for r in rows if r["expected_behavior"] == "answer" and r["answer_type"] == answer_type)


def pair_list_keys(rows: Iterable[Mapping[str, Any]]) -> frozenset[str]:
    """Ids of the answer rows whose answer_type is pair_list."""
    return _answer_keys(rows, "pair_list")


def object_keys(rows: Iterable[Mapping[str, Any]]) -> frozenset[str]:
    """Ids of the answer rows whose answer_type is object."""
    return _answer_keys(rows, "object")


def headline_excluded(rows: Iterable[Mapping[str, Any]]) -> frozenset[str]:
    """Ids of every answer row left out of the headline rates: the pair_list and object sets together."""
    rows = list(rows)
    return pair_list_keys(rows) | object_keys(rows)


def check_pins(rows: Iterable[Mapping[str, Any]]) -> None:
    """Raise ValueError unless each excluded set of the dev rows matches its pinned count and id-hash prefix."""
    rows = list(rows)
    for answer_type, (count, prefix) in HEADLINE_PINS.items():
        keys = _answer_keys(rows, answer_type)
        digest = hashlib.sha256("\n".join(sorted(keys)).encode()).hexdigest()
        if len(keys) != count or not digest.startswith(prefix):
            raise ValueError(f"{answer_type} set has {len(keys)} keys and sha256 {digest}; pinned {count} and {prefix}")
