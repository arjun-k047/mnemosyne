"""Offline analysis of cited-generation run logs against their manifests and the dev records.

A pass is one cited log with its manifest-1.json and, once it has finished, its manifest-1.done.json. Input that
cannot be trusted raises ValueError: a log line whose fields are not exactly those the runner writes for its
status, a qid outside the pass's expected keys, a line whose prompt_id, k, schema_variant or seed differs from the
manifest, a prompt id outside the prompt-id ledger, a prompt that rebuilt from the line's own presented doc_ids and
dev record does not hash to the line's prompt_sha256, a keys_sha256 that the manifest's selection rule does not
reproduce, and input files whose sha256 differs from the manifest. Everything else that makes a pass unfit to report
is a named banner reason (REASONS), and the analysis still prints under a NOT REPORTABLE banner.

Rows follow analysis.py: the billed (ok or blocked) line with the latest utc stands for its key, ties going to the
later line; an expected key with no billed line is a failed row, and a blocked one a blocked row. Each row carries
cited_metrics.row_result's fields and a label: malformed, abstained, failed, blocked or the score outcome, with an
incorrect answer row's outcome replaced by its shape (see shape). Shapes are a diagnostic only: a sentence-shaped
row is still incorrect and score() and every rate are unchanged.
"""

import argparse
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

import numpy as np

from mnemosyne.eval.analysis import (BLOCKED, BOOT_B, BOOT_SEED, FAILED, _f, _qci, _qstat, _spread,
                                     headline_rates, paired_diff_ci, rate, resamples)
from mnemosyne.eval.analysis import analyze as closed_book_analyze
from mnemosyne.eval.cited_metrics import METRICS_VERSION, aggregate_abstention, row_result
from mnemosyne.eval.dev_records import DevRecord, load_records, scoring_input
from mnemosyne.eval.golden import EXPECTED, occurs, read_jsonl, read_log, verify_index
from mnemosyne.eval.retrieval_run import DEV, INDEX, TYPE6
from mnemosyne.eval.scoring import HEADLINE_PINS, check_pins, object_keys, pair_list_keys, score
from mnemosyne.generation import cited_run
from mnemosyne.generation.cited_output import Ok, parse_reply
from mnemosyne.generation.closed_book import USAGE_FIELDS, git
from mnemosyne.generation.presented import external_ids

# The frozen cited prompt for the dev passes and the judge (amendment A17).
FROZEN_PROMPT = "cited-v3"
DEV_PREFIX = "92d65a1d"
# Fields of the lines closed_book.call writes for cited_run.run: the attempt fields, cited_run's extra fields, then
# the fields of the outcome. A billed reply that could not be read is an error line that keeps its tokens and cost.
_ATTEMPT = ("utc", "prompt_id", "qid", "sample", "attempt", "model", "location", "seed", "temperature",
            "thinking_level", "max_output_tokens", "type", "k", "schema_variant", "presented_doc_ids", "prompt_sha256")
_ERROR = ("status", "latency_s", "error_class", "error_code", "error_status", "error", "retryable", "usage_present")
LINE_KEYS = {
    "billed": frozenset((*_ATTEMPT, *USAGE_FIELDS, "status", "latency_s", "model_version", "finish_reason",
                         "block_reason", "cost_usd", "usage_present", "error_class", "text")),
    "error": frozenset((*_ATTEMPT, *_ERROR)),
    "error_billed": frozenset((*_ATTEMPT, *_ERROR, *USAGE_FIELDS, "cost_usd", "cost_read")),
}
_STATUS_KEYS = {"ok": ("billed",), "blocked": ("billed",), "error": ("error", "error_billed")}
BILLED = ("ok", "blocked")
EMPTY_SHA256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
PROMPT_FIELDS = ("prompt_id", "instruction_sha256", "question_template_sha256", "schema_sha256")
RESULT_CONFIG = ("model", "location", "thinking_level", "temperature", "max_output_tokens")
HASH_FIELDS = ("dev_sha256", "index_sha256", "ranking_log_sha256")
SEEDS = [1, 2, 3]
REASONS = ("dirty tree", "mixed heads", "mixed prompt ids", "prompt not frozen", "mixed k", "seeds not 1,2,3",
           "mixed result config", "subset, not full dev", "incomplete pass", "metrics version")
SETS = ("id_set", "string_set")
DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")
# The paired comparison: cited passes at this k against the closed-book comparator's cells (A5, design 8).
PAIRED_K, COMPARATOR = 10, "abstain-v1"
# A run id names files in --out-dir, so it may hold no path separator and no "..".
RUN_ID_RE = re.compile(r"[A-Za-z0-9._-]+")


def check_fields(lines: Iterable[Mapping[str, Any]]) -> None:
    """Raise ValueError, naming the 1-based line number, unless each line's fields are exactly one LINE_KEYS set
    allowed for its status."""
    for i, line in enumerate(lines, 1):
        allowed = [LINE_KEYS[k] for k in _STATUS_KEYS.get(line.get("status"), ())]
        if not allowed:
            raise ValueError(f"line {i}: status {line.get('status')!r} is not ok, blocked or error")
        if set(line) not in allowed:
            best = min(allowed, key=lambda s: len(s ^ set(line)))
            raise ValueError(f"line {i}: missing fields {sorted(best - set(line))}, "
                             f"extra fields {sorted(set(line) - best)}")


def prompt_name(x: Mapping[str, Any]) -> str:
    """The prompt-id ledger entry (a cited_run.PROMPTS key) that a manifest's or line's prompt_id names
    with its own k and schema variant; ValueError when there is none."""
    for name in cited_run.PROMPTS:
        if cited_run.prompt_id(x["k"], x["schema_variant"], name) == x["prompt_id"]:
            return name
    raise ValueError(f"prompt id {x['prompt_id']!r} at k={x['k']} is not in the prompt-id ledger")


def expected_keys(manifest: Mapping[str, Any], records: Sequence[DevRecord]) -> list[str]:
    """The pass's keys, rebuilt from manifest["selection"] with the runner's own selection rule; ValueError unless
    their sha256, one key per line, equals the selection's keys_sha256 (the manifest stores no key list)."""
    sel = manifest["selection"]
    if sel["rule"] in ("all", "subset"):
        chosen, _ = cited_run.select_records(list(records), sel.get("types"), sel.get("limit_per_type"),
                                             sel.get("seed"))
    elif sel["rule"] == "per_stratum":
        chosen, _ = cited_run.select_strata(list(records), sel["per_stratum"], sel["seed"])
    else:
        raise ValueError(f"selection rule {sel['rule']!r} is not all, subset or per_stratum")
    keys = [r.key for r in chosen]
    if cited_run.sha256("".join(f"{k}\n" for k in keys)) != sel["keys_sha256"]:
        raise ValueError("rebuilt keys do not match the selection's keys_sha256")
    return keys


def check_lines(lines: Iterable[Mapping[str, Any]], manifest: Mapping[str, Any], keys: Iterable[str]) -> None:
    """Raise ValueError, naming the line number, on a qid outside keys or a cited_run.LINE_FIELDS value that
    differs from the manifest's."""
    keys = set(keys)
    for i, line in enumerate(lines, 1):
        if line["qid"] not in keys:
            raise ValueError(f"line {i}: qid is not among the pass's expected keys")
        for f in cited_run.LINE_FIELDS:
            if line[f] != manifest[f]:
                raise ValueError(f"line {i}: {f} differs from the manifest")


def check_hashes(manifest: Mapping[str, Any], disk: Mapping[str, Any]) -> None:
    """Raise ValueError when an input hash recorded in the manifest differs from the file on disk (disk holds
    HASH_FIELDS in the manifest's shape)."""
    for f in HASH_FIELDS:
        if manifest[f] != disk[f]:
            raise ValueError(f"{f} in the manifest differs from the files on disk")


def check_prompts(lines: Iterable[Mapping[str, Any]], by_key: Mapping[str, DevRecord],
                  doc_text: Mapping[str, str]) -> None:
    """Rebuild every line's prompt with cited_run.contents from its dev record, its presented doc_ids' texts and
    its prompt id's instruction; raise ValueError, naming the line number, unless it hashes to the line's
    prompt_sha256, or when the line's question is absent from the dev records."""
    for i, line in enumerate(lines, 1):
        if (record := by_key.get(line["qid"])) is None:
            raise ValueError(f"line {i}: question is absent from the dev records")
        texts = tuple(doc_text[d] for d in line["presented_doc_ids"])
        if cited_run.sha256(cited_run.contents(record, texts, prompt_name(line))) != line["prompt_sha256"]:
            raise ValueError(f"line {i}: prompt_sha256 differs from the rebuilt prompt")


def _leaves(gold: Any) -> list[str]:
    """Gold values as strings, the "status" label left out; numbers in Decimal form, dates cut to YYYY-MM-DD."""
    if isinstance(gold, dict):
        return [x for k, v in gold.items() if k != "status" for x in _leaves(v)]
    if isinstance(gold, list):
        return [x for v in gold for x in _leaves(v)]
    if isinstance(gold, (int, float)) and not isinstance(gold, bool):
        return [str(Decimal(str(gold)))]
    return [gold[:10] if DATE_RE.match(gold) else gold]


def _norm(s: str) -> str:
    return " ".join(s.split()).casefold()


def shape(answer_type: str, gold: Any, answer: Any) -> str:
    """The shape of an answer already scored incorrect on an answer row, decided in this order:

    1. bare_scalar_for_set: answer_type is id_set or string_set, the answer is a string, the gold has exactly one
       element and the answer equals it after whitespace folding and casefolding. Checked first, so a bare scalar
       answer is never sentence-shaped.
    2. sentence_shaped: the gold has leaves and every leaf occurs (golden.occurs, both sides folded) in the answer,
       taken as a string or else as its JSON text.
    3. other_incorrect.
    """
    if (answer_type in SETS and isinstance(answer, str) and isinstance(gold, list) and len(gold) == 1
            and _norm(answer) == _norm(gold[0])):
        return "bare_scalar_for_set"
    ans = _norm(answer if isinstance(answer, str) else json.dumps(answer))
    leaves = _leaves(gold)
    return "sentence_shaped" if leaves and all(occurs(_norm(x), ans) for x in leaves) else "other_incorrect"


def _empty(record: DevRecord, scored: Mapping[str, Any]) -> dict[str, Any]:
    """A row with no reply to judge, in row_result's shape."""
    return {"key": record.key, "type": record.type, "expected_behavior": record.expected_behavior,
            "malformed": None, "abstain": None, "validity": None, "citations": 0, "invalid_citations": 0,
            "document": {"status": None}, "id": {"status": None}, "score": dict(scored)}


def row_results(lines: Sequence[Mapping[str, Any]], keys: Iterable[str], by_key: Mapping[str, DevRecord],
                ext_id: Mapping[str, str]) -> list[dict[str, Any]]:
    """One row per expected key, in key order: row_result of its latest billed line, or a failed or blocked row,
    with status, answer_type, template_id, thought_tokens, shape and label added."""
    latest: dict[str, tuple[str, int]] = {}
    for i, line in enumerate(lines):
        if line["status"] in BILLED and (line["utc"], i) >= latest.get(line["qid"], ("", -1)):
            latest[line["qid"]] = (line["utc"], i)
    out = []
    for key in keys:
        record = by_key[key]
        line = lines[latest[key][1]] if key in latest else None
        status, shaped = (line["status"] if line else "failed"), None
        if status == "ok":
            row = row_result(record, line["presented_doc_ids"], line["text"], line["finish_reason"], ext_id)
            outcome = row["score"]["outcome"]
            if row["malformed"] is not None:
                label = "malformed"
            elif row["abstain"]:
                label = "abstained"
            elif outcome == "incorrect" and record.expected_behavior == "answer":
                parsed = parse_reply(line["text"], line["finish_reason"], line["presented_doc_ids"])
                assert isinstance(parsed, Ok)
                label = shaped = shape(record.answer_type, record.gold, parsed.answer)
            else:
                label = outcome
        else:
            row, label = _empty(record, BLOCKED if status == "blocked" else FAILED), status
        out.append(row | {"status": status, "answer_type": record.answer_type, "template_id": record.template_id,
                          "thought_tokens": line.get("thought_tokens") if line else None, "shape": shaped,
                          "label": label})
    return out


def reasons(passes: Sequence[Mapping[str, Any]]) -> list[str]:
    """The REASONS, in that order, that hold for passes analysed together; each pass is a mapping with its
    manifest, its done file (None when absent) and its rows."""
    ms = [p["manifest"] for p in passes]

    def mixed(*fields: str) -> bool:
        return len({json.dumps([m[f] for f in fields], sort_keys=True) for m in ms}) > 1

    held = {
        "dirty tree": any(m["dirty"] or m["dirty_sha256"] != EMPTY_SHA256 for m in ms),
        "mixed heads": mixed("git_head"),
        "mixed prompt ids": mixed(*PROMPT_FIELDS),
        "prompt not frozen": any(prompt_name(m) != FROZEN_PROMPT for m in ms),
        "mixed k": mixed("k") or any(m["k"] != m["primary_k"] for m in ms),
        "seeds not 1,2,3": sorted(m["seed"] for m in ms) != SEEDS,
        "mixed result config": mixed(*RESULT_CONFIG),
        "subset, not full dev": any(m["selection"]["rule"] != "all" for m in ms),
        "incomplete pass": any(p["done"] is None or p["done"].get("status") != "complete"
                               or any(r["label"] == "failed" for r in p["rows"]) for p in passes),
        "metrics version": any(m["metrics_version"] != METRICS_VERSION for m in ms),
    }
    return [r for r in REASONS if held[r]]


def banner(held: Sequence[str], require_reportable: bool = False) -> list[str]:
    """The first two output lines: REPORTABLE or NOT REPORTABLE (reasons), then "dev split". With
    require_reportable, any reason raises ValueError instead, so no metric is printed."""
    first = f"NOT REPORTABLE ({', '.join(held)})" if held else "REPORTABLE"
    if held and require_reportable:
        raise ValueError(f"{first}; --require-reportable prints no metrics")
    return [first, "dev split"]


def _pin_rows(records: Iterable[DevRecord]) -> list[dict[str, Any]]:
    """Records as the dev-row mappings scoring's excluded-set functions read."""
    return [{"id": r.key, "expected_behavior": r.expected_behavior, "answer_type": r.answer_type} for r in records]


def headline(rows: Sequence[Mapping[str, Any]], excluded: Mapping[str, frozenset[str]]) -> dict[str, Any]:
    """Answer-row score outcome counts, accuracy over attempted and coverage over n (amendments A13, A15): the
    headline over answer rows less both excluded sets, each set alone, and the raw line with nothing excluded.
    Over-abstention (cited_metrics.aggregate_abstention) leaves out the object rows; its secondary line leaves out
    both sets."""
    answer = [r for r in rows if r["expected_behavior"] == "answer"]
    both = excluded["pair_list"] | excluded["object"]

    def outcomes(keep) -> list[str]:
        return [r["score"]["outcome"] for r in answer if keep(r["key"])]

    return {"headline": headline_rates(outcomes(lambda k: k not in both)),
            "pair_list": headline_rates(outcomes(lambda k: k in excluded["pair_list"])),
            "object": headline_rates(outcomes(lambda k: k in excluded["object"])),
            "raw": headline_rates(outcomes(lambda k: True)),
            "over_abstention": aggregate_abstention([r for r in rows if r["key"] not in excluded["object"]]
                                                    )["over_abstention"],
            "over_abstention_secondary": aggregate_abstention([r for r in rows if r["key"] not in both]
                                                              )["over_abstention"]}


def labels(rows: Sequence[Mapping[str, Any]], excluded: Mapping[str, frozenset[str]]) -> dict[str, Any]:
    """Label counts per group (gradable: answer rows less both sets; pair_list; object; abstain-expected: every
    other row) and answer_type, with an ALL line per group; zero counts are left out."""
    def group(r: Mapping[str, Any]) -> str:
        if r["expected_behavior"] != "answer":
            return "abstain-expected"
        return next((name for name, keys in excluded.items() if r["key"] in keys), "gradable")

    out: dict[str, dict[str, Counter]] = {g: {} for g in ("gradable", "pair_list", "object", "abstain-expected")}
    for r in rows:
        for t in (r["answer_type"], "ALL"):
            out[group(r)].setdefault(t, Counter())[r["label"]] += 1
    return {g: {t: {"n": sum(c.values()), **c} for t, c in sorted(ts.items())} for g, ts in out.items()}


def thinking_table(rows: Iterable[Mapping[str, Any]]) -> dict[str, Any]:
    """Per answer_type, over rows with an ok line: n, rows with thought_tokens > 0 (a missing count is 0) and how
    many of them abstained, the same for the rest, and the abstain rate of each part."""
    out: dict[str, dict[str, int]] = {}
    for r in rows:
        if r["status"] != "ok":
            continue
        g = out.setdefault(r["answer_type"], Counter())
        part = "thought" if (r["thought_tokens"] or 0) > 0 else "no_thought"
        g["n"] += 1
        g[part] += 1
        g[f"abstained_{part}"] += r["label"] == "abstained"
    return {t: {**{f: g[f] for f in ("n", "thought", "abstained_thought", "no_thought", "abstained_no_thought")},
                "rate_thought": rate(g["abstained_thought"], g["thought"]),
                "rate_no_thought": rate(g["abstained_no_thought"], g["no_thought"])} for t, g in sorted(out.items())}


def sensitivity(lines: Iterable[Mapping[str, Any]], by_key: Mapping[str, DevRecord],
                excluded: Mapping[str, frozenset[str]]) -> dict[str, int]:
    """Amendment A16's diagnostic for a closed-book log: of its ok lines on answer rows less both excluded sets
    (n), those that score() gives incorrect and shape() calls sentence_shaped."""
    both = excluded["pair_list"] | excluded["object"]
    k = n = 0
    for line in lines:
        record = by_key[line["qid"]]
        if line["status"] != "ok" or record.expected_behavior != "answer" or record.key in both:
            continue
        n += 1
        if score(scoring_input(record), line["text"], line["finish_reason"])["outcome"] == "incorrect":
            k += shape(record.answer_type, record.gold, json.loads(line["text"])["answer"]) == "sentence_shaped"
    return {"sentence_shaped": k, "n": n}


def _per_question(rows: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """One question's indicators, each the mean over its rows (one row per pass)."""
    def mean(f) -> float:
        return sum(map(f, rows)) / len(rows)

    return {"correct": mean(lambda r: r["score"]["outcome"] == "correct"),
            "attempted": mean(lambda r: r["score"]["outcome"] in ("correct", "incorrect")),
            "abstained": mean(lambda r: r["malformed"] is None and bool(r["abstain"])),
            "correct_abstain": mean(lambda r: r["malformed"] is None and r["score"]["outcome"] == "correct_abstain")}


def _by_question(passes: Iterable[Mapping[str, Any]]) -> dict[str, list[Mapping[str, Any]]]:
    """Every pass's rows grouped by question key, in pass order."""
    by_q: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for p in passes:
        for r in p["rows"]:
            by_q[r["key"]].append(r)
    return by_q


def _pooled_rates(qids: Sequence[str], q: Mapping[str, Mapping[str, float]], rows: int,
                  idx: np.ndarray | None) -> dict[str, Any]:
    """Question-level rates over qids: accuracy is the sum of the questions' correct values over the sum of their
    attempted values; coverage, abstained and correct_abstain are means over questions."""
    v = {f: np.array([q[k][f] for k in qids], float) for f in ("correct", "attempted", "abstained", "correct_abstain")}
    one = np.ones(len(qids))
    return {"questions": len(qids), "rows": rows, "accuracy": _qstat(v["correct"], v["attempted"], idx),
            "coverage": _qstat(v["attempted"], one, idx), "abstained": _qstat(v["abstained"], one, idx),
            "correct_abstain": _qstat(v["correct_abstain"], one, idx)}


def pool(passes: Sequence[Mapping[str, Any]], excluded: Mapping[str, frozenset[str]]) -> dict[int, dict[str, Any]]:
    """Each k's passes pooled apart from every other k; a pass maps manifest and rows.

    The unit is the question: its value is the mean over the passes that hold it (one row each), and a rate is
    taken over questions, as analysis._question_level does, with question-level percentile bootstrap intervals
    (analysis.resamples, BOOT_B and BOOT_SEED; sets resampled in the order headline, pair_list, object, raw,
    over_abstention, over_abstention_secondary, abstain_expected, then each answer_type in ascending order). The
    headline leaves out both excluded sets (A15), each set is counted alone (A13), raw excludes nothing,
    over-abstention leaves out the object rows and its secondary line both sets. per_seed holds each pass's
    row-level headline accuracy and coverage and its over-abstention, and spread their mean, min and max.
    """
    both = excluded["pair_list"] | excluded["object"]
    out = {}
    for k in sorted({p["manifest"]["k"] for p in passes}):
        group = [p for p in passes if p["manifest"]["k"] == k]
        by_q = _by_question(group)
        first = {key: rs[0] for key, rs in by_q.items()}
        answer = sorted(key for key, r in first.items() if r["expected_behavior"] == "answer")
        types = sorted({first[key]["answer_type"] for key in answer})
        sets = {"headline": [q for q in answer if q not in both],
                "pair_list": [q for q in answer if q in excluded["pair_list"]],
                "object": [q for q in answer if q in excluded["object"]],
                "raw": answer,
                "over_abstention": [q for q in answer if q not in excluded["object"]],
                "over_abstention_secondary": [q for q in answer if q not in both],
                "abstain_expected": sorted(key for key, r in first.items() if r["expected_behavior"] == "abstain"),
                **{("type", t): [q for q in answer if first[q]["answer_type"] == t] for t in types}}
        q = {key: _per_question(rs) for key, rs in by_q.items()}
        tables = {name: _pooled_rates(qs, q, sum(len(by_q[x]) for x in qs), idx)
                  for (name, qs), idx in zip(sets.items(), resamples([len(qs) for qs in sets.values()]))}
        per_seed = []
        for p in group:
            h = headline(p["rows"], excluded)
            per_seed.append({"seed": p["manifest"]["seed"], "accuracy": h["headline"]["accuracy"]["value"],
                             "coverage": h["headline"]["coverage"]["value"],
                             "over_abstention": h["over_abstention"]["abstained"]["value"]})
        out[k] = {name: t for name, t in tables.items() if not isinstance(name, tuple)} | {
            "passes": len(group), "types": {name[1]: t for name, t in tables.items() if isinstance(name, tuple)},
            "per_seed": per_seed,
            "spread": {f: _spread([s[f] for s in per_seed]) for f in ("accuracy", "coverage", "over_abstention")}}
    return out


def _closed_question(outcomes: Sequence[str]) -> dict[str, float]:
    """A closed-book question's indicators, each the mean over its samples."""
    return {f: sum(o in os for o in outcomes) / len(outcomes)
            for f, os in (("correct", ("correct",)), ("attempted", ("correct", "incorrect")),
                          ("correct_abstain", ("correct_abstain",)))}


def paired(passes: Sequence[Mapping[str, Any]], closed: Mapping[str, Any], excluded: Mapping[str, frozenset[str]],
           by_key: Mapping[str, DevRecord]) -> list[dict[str, Any]]:
    """Cited passes at PAIRED_K minus each abstain-v1 closed-book cell (A5), paired by question id (design 8).

    closed is an analysis.analyze result. A question's value is its mean over the passes or samples of one system.
    The answer questions are those both systems scored, less both excluded sets (A15); the abstain-expected
    questions are those both scored. Questions held by one system only, and the excluded sets, are counted under
    excluded. correct_share and coverage are differences of question means (cited minus closed-book) with
    analysis.paired_diff_ci intervals, as is the abstain-expected correct rate; the answer then the abstain
    questions are resampled with analysis.resamples (BOOT_B, BOOT_SEED). A cell of another prompt is skipped.
    """
    group = [p for p in passes if p["manifest"]["k"] == PAIRED_K]
    if not group:
        return []
    cited = {k: _per_question(rs) for k, rs in _by_question(group).items()}
    both = excluded["pair_list"] | excluded["object"]

    def of(keys, behavior: str) -> set[str]:
        return {q for q in keys if by_key[q].expected_behavior == behavior}

    out = []
    for cell, c in sorted(closed["cells"].items()):
        if cell.split("/")[0] != COMPARATOR:
            out.append({"cell": cell, "skipped": f"not the {COMPARATOR} comparator (A5)"})
            continue
        cb = {q: _closed_question(os) for q, os in c["outcomes"].items()}
        ca, cba = of(cited, "answer"), of(cb, "answer")
        answer = sorted((ca & cba) - both)
        abstain = sorted(of(cited, "abstain") & of(cb, "abstain"))
        idx_a, idx_b = resamples([len(answer), len(abstain)])

        def diff(keys: list[str], f: str, idx: np.ndarray | None) -> dict[str, Any]:
            a = np.array([cb[q][f] for q in keys], float)
            b = np.array([cited[q][f] for q in keys], float)
            return {"cited": float(b.mean()) if keys else None, "closed_book": float(a.mean()) if keys else None,
                    "value": float(b.mean() - a.mean()) if keys else None,
                    "ci95": None if idx is None else paired_diff_ci(a, b, idx)}

        out.append({"cell": cell, "k": PAIRED_K, "questions": len(answer), "abstain_questions": len(abstain),
                    "excluded": {"cited_only": len(ca - cba), "cited_only_type6": sum(by_key[q].type == 6
                                                                                     for q in ca - cba),
                                 "closed_book_only": len(cba - ca), "pair_list": len(ca & cba & excluded["pair_list"]),
                                 "object": len(ca & cba & excluded["object"])},
                    "correct_share": diff(answer, "correct", idx_a), "coverage": diff(answer, "attempted", idx_a),
                    "correct_abstain": diff(abstain, "correct_abstain", idx_b),
                    "bootstrap": {"b": BOOT_B, "seed": BOOT_SEED, "level": 0.95}})
    return out


def closed_book_reasons(closed: Mapping[str, Any]) -> list[str]:
    """Banner reasons from the closed-book side: its own not-reportable reasons, and a cell without samples 0-2."""
    return ([f"closed-book {r}" for r in closed["provenance"]["not_reportable"]]
            + (["closed-book samples not 0,1,2"] if any(c["samples"] != 3 for c in closed["cells"].values())
               else []))


def analyze(passes: Sequence[Mapping[str, Any]], records: Sequence[DevRecord], doc_text: Mapping[str, str],
            ext_id: Mapping[str, str], closed_book: Sequence[tuple[str, Sequence[Mapping[str, Any]]]],
            closed_manifests: Mapping[str, Mapping[str, Any]] | None = None,
            dev_rows: Sequence[Mapping[str, Any]] = (), dev_sha256: str = "") -> dict[str, Any]:
    """Check the excluded-set pins first (scoring.check_pins), then every pass's lines, then build each pass's
    tables, the pooled tables per k, each closed-book log's A16 line and, when closed_manifests is given, the
    paired comparison against analysis.analyze(closed_book, closed_manifests, dev_rows, dev_sha256), whose
    reasons join the banner. A pass maps log, manifest, done (None when absent) and lines; closed_book holds
    (name, lines) pairs. Raises ValueError as the module docstring says."""
    pin_rows = _pin_rows(records)
    check_pins(pin_rows)
    excluded = {"pair_list": pair_list_keys(pin_rows), "object": object_keys(pin_rows)}
    by_key = {r.key: r for r in records}
    built = []
    for p in passes:
        m, lines = p["manifest"], p["lines"]
        check_fields(lines)
        keys = expected_keys(m, records)
        check_lines(lines, m, keys)
        check_prompts(lines, by_key, doc_text)
        built.append({**p, "rows": row_results(lines, keys, by_key, ext_id)})
    closed = closed_book_analyze(list(closed_book), dict(closed_manifests), list(dev_rows), dev_sha256) \
        if closed_manifests else None
    held = reasons(built) + (closed_book_reasons(closed) if closed else [])
    return {"reasons": held,
            "provenance": {"reportable": not held, "comparator": COMPARATOR,
                           "pins": {"check": "passed", "pinned": {t: list(v) for t, v in HEADLINE_PINS.items()}}},
            "pooled": pool(built, excluded), "paired": paired(built, closed, excluded, by_key) if closed else [],
            "passes": [{"log": p["log"], "prompt_id": p["manifest"]["prompt_id"], "seed": p["manifest"]["seed"],
                        "n": len(p["rows"]), "headline": headline(p["rows"], excluded),
                        "labels": labels(p["rows"], excluded), "thinking": thinking_table(p["rows"])}
                       for p in built],
            "sensitivity": [{"log": name, **sensitivity(lines, by_key, excluded)} for name, lines in closed_book]}


def _fmt(r: Mapping[str, Any]) -> str:
    if r["value"] is None:
        return f"{r['k']}/{r['n']} = n/a"
    lo, hi = r["wilson95"]
    return f"{r['k']}/{r['n']} = {r['value']:.4f} [Wilson95 {lo:.4f}, {hi:.4f}]"


def _accuracy_line(name: str, h: Mapping[str, Any]) -> str:
    counts = " ".join(f"{k}={h[k]}" for k in ("correct", "incorrect", "declined", "malformed", "blocked", "failed"))
    return f"{name} n={h['n']}: {counts}; accuracy {_fmt(h['accuracy'])}; coverage {_fmt(h['coverage'])}"


def _abstention_line(name: str, o: Mapping[str, Any]) -> str:
    return (f"{name} n={o['n']}: abstained {_fmt(o['abstained'])}; unjustified {_fmt(o['unjustified'])}; "
            f"justified {_fmt(o['justified'])}; retriever_missed {o['retriever_missed']}; malformed {o['malformed']}")


POOLED_LINES = (("headline", "headline (answer rows less pair_list and object)", ("accuracy", "coverage")),
                ("pair_list", "pair_list (excluded from headline)", ("accuracy", "coverage")),
                ("object", "object (excluded from headline)", ("accuracy", "coverage")),
                ("raw", "raw (all answer rows, nothing excluded)", ("accuracy", "coverage")),
                ("over_abstention", "over-abstention (answer rows less object)", ("abstained",)),
                ("over_abstention_secondary", "over-abstention secondary (answer rows less object and pair_list)",
                 ("abstained",)),
                ("abstain_expected", "abstain-expected", ("correct_abstain",)))
SPREAD = ("accuracy", "coverage", "over_abstention")


def _pooled_line(name: str, t: Mapping[str, Any], fields: Sequence[str]) -> str:
    return f"{name} questions {t['questions']} rows {t['rows']} " + " ".join(f"{f} {_qci(t[f])}" for f in fields)


def render(result: Mapping[str, Any], require_reportable: bool = False) -> str:
    """The banner lines first, then each pass's lines and tables (row-level Wilson intervals), the pooled tables
    per k and the paired comparisons (question-level bootstrap intervals), then the A16 lines. A run record
    (result["run"]), when present, follows the banner."""
    out = banner(result["reasons"], require_reportable)
    if run := result.get("run"):
        out += [f"analysis git_head {run['git_head']} dirty {run['dirty']}", f"command {run['command']}",
                *(f"input sha256 {sha} {path}" for path, sha in run["inputs"].items())]
    for p in result["passes"]:
        h = p["headline"]
        out += ["", f"== pass {p['log']} prompt_id {p['prompt_id']} seed {p['seed']} rows {p['n']}",
                _accuracy_line("headline answer accuracy (answer rows less pair_list and object)", h["headline"]),
                _accuracy_line("pair_list (excluded from headline)", h["pair_list"]),
                _accuracy_line("object (excluded from headline)", h["object"]),
                _accuracy_line("raw answer accuracy (all answer rows, nothing excluded)", h["raw"]),
                _abstention_line("over-abstention (answer rows less object)", h["over_abstention"]),
                _abstention_line("over-abstention secondary (answer rows less object and pair_list)",
                                 h["over_abstention_secondary"]),
                "labels per group and answer_type (shapes are a diagnostic; every shape is an incorrect row):"]
        for g, ts in p["labels"].items():
            out += [f"  {g}\t{t}\t" + " ".join(f"{k}={v}" for k, v in c.items()) for t, c in ts.items()]
        out.append("thinking per answer_type (ok rows; thought = thought_tokens > 0):")
        out += [f"  {t}\tn={g['n']}\tthought={g['thought']} abstained {_fmt(g['rate_thought'])}\t"
                f"no_thought={g['no_thought']} abstained {_fmt(g['rate_no_thought'])}" for t, g in p["thinking"].items()]
    for k, t in result.get("pooled", {}).items():
        out += ["", f"== pooled k={k}: passes {t['passes']} (unit the question, its value the mean over passes; "
                f"percentile bootstrap B {BOOT_B} seed {BOOT_SEED}, 95%)"]
        out += [_pooled_line(name, t[key], fields) for key, name, fields in POOLED_LINES]
        out += [_pooled_line(f"type {a}", x, ("accuracy", "coverage", "abstained")) for a, x in t["types"].items()]
        out += [f"seed {e['seed']} (row-level) " + " ".join(f"{f} {_f(e[f])}" for f in SPREAD) for e in t["per_seed"]]
        out.append("spread over seeds " + " ".join(
            f"{f} " + ("-" if v is None else f"mean {_f(v['mean'])} min {_f(v['min'])} max {_f(v['max'])}")
            for f, v in t["spread"].items()))
    for g in result.get("paired", []):
        if "skipped" in g:
            out += ["", f"== paired k={PAIRED_K}: {g['cell']} skipped, {g['skipped']}"]
            continue
        b, x = g["bootstrap"], g["excluded"]
        out += ["", f"== paired k={g['k']}: cited minus closed-book {g['cell']} (question ids both systems scored; "
                f"unit the question, its value the mean over its passes or samples; percentile bootstrap B {b['b']} "
                f"seed {b['seed']}, {b['level']:.0%})",
                f"answer questions {g['questions']} less pair_list and object; excluded pair_list {x['pair_list']} "
                f"object {x['object']} cited only {x['cited_only']} (type 6 {x['cited_only_type6']}) closed-book only "
                f"{x['closed_book_only']}",
                *(f"{f} cited {_f(g[f]['cited'])} closed-book {_f(g[f]['closed_book'])} difference "
                  f"{_qci(g[f], '+.3f')}" for f in ("correct_share", "coverage")),
                f"abstain-expected questions {g['abstain_questions']} correct_abstain cited "
                f"{_f(g['correct_abstain']['cited'])} closed-book {_f(g['correct_abstain']['closed_book'])} "
                f"difference {_qci(g['correct_abstain'], '+.3f')}"]
    for s in result["sensitivity"]:
        pct = f" ({s['sentence_shaped'] / s['n']:.1%})" if s["n"] else ""
        out.append(f"A16 diagnostic, closed-book {s['log']}: sentence_shaped {s['sentence_shaped']} of {s['n']} ok "
                   f"answer lines less pair_list and object{pct}")
    return "\n".join(out) + "\n"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _read_lines(path: Path) -> list[dict[str, Any]]:
    lines, partial = read_log(path)
    if partial:
        raise ValueError(f"{path}: partial final line {partial}")
    return lines


def run_id(value: str) -> str:
    """value when it is a run id: letters, digits, "-", "_" and "." only, and no ".."."""
    if not RUN_ID_RE.fullmatch(value) or ".." in value:
        raise argparse.ArgumentTypeError(f"invalid run id {value!r}: letters, digits, '-', '_' and '.' only, no '..'")
    return value


def main(argv: list[str] | None = None) -> int:
    """Read the passes, the dev records, the index documents and any closed-book logs and manifests from the repo
    root, then write render(analyze(...)) to <out dir>/<run id>.txt and the analysis to <run id>.json, and print
    the text. Every ValueError, a pin failure included, an invalid run id and an output file that already exists
    exit non-zero with no metric printed and nothing written."""
    p = argparse.ArgumentParser(description="Analyse cited run logs against their manifests; no network.")
    p.add_argument("logs", nargs="+", type=Path, help="cited logs, each with its manifest-1.json beside it")
    p.add_argument("--closed-book", nargs=2, action="append", default=[], type=Path, metavar=("LOG", "MANIFEST"),
                   help="closed-book log and its manifest for the A16 line")
    p.add_argument("--require-reportable", action="store_true",
                   help="exit non-zero, printing no metrics, when any banner reason holds")
    p.add_argument("--run-id", required=True, type=run_id)
    p.add_argument("--out-dir", type=Path, default=Path("runs"))
    args = p.parse_args(argv)
    if missing := next((x for x in (DEV, TYPE6, INDEX / "documents.jsonl") if not x.exists()), None):
        print(f"cited_analysis: {missing} not found; run from the repo root", file=sys.stderr)
        return 2
    txt, js = (args.out_dir / f"{args.run_id}{s}" for s in (".txt", ".json"))
    if existing := [str(x) for x in (txt, js) if x.exists()]:
        sys.exit(f"cited_analysis: {', '.join(existing)} exists; outputs are never overwritten")
    try:
        if not (dev_sha := _sha(DEV)).startswith(DEV_PREFIX):
            raise ValueError(f"{DEV}: sha256 prefix {dev_sha[:8]}, expected {DEV_PREFIX}")
        records = load_records()
        documents = read_jsonl(INDEX / "documents.jsonl")
        index = verify_index(INDEX, EXPECTED)
        passes, inputs = [], {str(p): _sha(p) for p in (DEV, TYPE6)}
        for log in args.logs:
            # shortcut: a resumed pass (manifest-2 onwards) is refused, not merged; add merging when one exists.
            if list(log.parent.glob(f"{log.stem}.manifest-[2-9]*.json")):
                raise ValueError(f"{log}: resumed passes are not supported")
            mpath, dpath = (log.parent / f"{log.stem}.manifest-1{s}.json" for s in ("", ".done"))
            m = json.loads(mpath.read_text(encoding="utf-8"))
            check_hashes(m, {"dev_sha256": {p.name: _sha(p) for p in (DEV, TYPE6)}, "index_sha256": index,
                             "ranking_log_sha256": _sha(Path(m["ranking_log"]))})
            done = json.loads(dpath.read_text(encoding="utf-8")) if dpath.exists() else None
            passes.append({"log": str(log), "manifest": m, "done": done, "lines": _read_lines(log)})
            inputs |= {str(x): _sha(x) for x in (log, mpath, *([dpath] if done else []))}
        closed, closed_manifests = [], {}
        for log, mpath in args.closed_book:
            closed_manifests[str(mpath)] = json.loads(mpath.read_text(encoding="utf-8"))
            if closed_manifests[str(mpath)]["dev_sha256"] != dev_sha:
                raise ValueError(f"{mpath}: dev_sha256 differs from {DEV}")
            closed.append((str(log), _read_lines(log)))
            inputs |= {str(log): _sha(log), str(mpath): _sha(mpath)}
        result = analyze(passes, records, {d["doc_id"]: d["text"] for d in documents}, external_ids(documents),
                         closed, closed_manifests, read_jsonl(DEV), dev_sha)
        result["run"] = {"git_head": git("rev-parse", "HEAD").decode().strip(),
                         "dirty": bool(git("status", "--porcelain")), "command": " ".join(sys.argv),
                         "inputs": inputs}
        text = render(result, args.require_reportable)
        data = json.dumps(result, indent=2, sort_keys=True) + "\n"
    except ValueError as e:
        sys.exit(f"cited_analysis: {e}")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for path, content in ((txt, text), (js, data)):
        with path.open("x", encoding="utf-8") as f:
            f.write(content)
    print(text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
