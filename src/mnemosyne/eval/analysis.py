"""Analysis of closed-book run logs against their manifests; rows are scored by score() and counted by aggregate().

A cell is (prompt id, thinking setting, temperature). Its expected keys are the union of its manifests' qids times
each manifest's sample count, so a key with no billed (ok or blocked) attempt is counted failed and stays in every
denominator but accuracy's. A key whose billed reply was blocked is counted blocked: not an attempt and not failed,
in coverage's n but not in the fabrication denominator. Of several attempt lines for one key the billed one with
the latest utc is used, ties going to the later file and line in input order, and the others are counted superseded.
Provenance is not reportable when any manifest is dirty or records no sample count (it came from --samples), or the
manifests differ in head, dirty hash, result config or a cell's prompt hash; the first line names the reasons.
A Run settings line follows it with each cell's run-control values; they do not affect reportability.
Headline rates and paired differences between cells carry question-level percentile bootstrap intervals; the Wilson
intervals on row counts are row-level and anti-conservative, since the samples of a question are not independent.
A last section gives row-level headline answer rates over the answer rows less scoring.headline_excluded() (the
pair_list and object rows), with each excluded set counted on a line of its own; the earlier lines are unchanged.
Each cell also keeps its row outcomes per qid in sample order, for comparisons paired by question.
"""

import datetime
import math
from collections import defaultdict
from typing import Any

import numpy as np

from mnemosyne.eval.scoring import (OUTCOMES, aggregate, finish_reason_name, headline_excluded, object_keys,
                                    pair_list_keys, score)

DIRTY_OR_MIXED = "dirty or mixed provenance"
NOT_REPORTABLE = f"NOT REPORTABLE ({DIRTY_OR_MIXED})"
SAMPLES_FROM_CLI = "samples taken from the command line"
# Config fields that change results apart from the cell itself; run-control fields such as the budget are left out.
RESULT_CONFIG = ("model", "location", "seed", "max_output_tokens")
# Run-control fields shown per cell; None where a manifest predates the field.
RUN_SETTINGS = ("timeout_s", "max_attempts", "concurrency")
Z95 = 1.959963984540054
FAILED = {"outcome": "failed", "precision": None, "recall": None, "truncated": False, "stopped_early": False}
BLOCKED = FAILED | {"outcome": "blocked"}
RATES = ("accuracy", "coverage", "fabrication")
BOOT_B, BOOT_SEED = 10_000, 20261030
HEADLINE_COUNTS = ("correct", "incorrect", "declined", "malformed", "blocked", "failed")
# Type 2 asks for every member of a set, so it reports partial credit (precision and recall) instead of accuracy.
PARTIAL_CREDIT_TYPE = 2


def resamples(sizes: list[int], seed: int = BOOT_SEED, b: int = BOOT_B) -> list[np.ndarray | None]:
    """One (b, n) matrix of question indices drawn with replacement per size, in order from one
    default_rng(seed); None (and no draw) for a size of 0."""
    rng = np.random.default_rng(seed)
    return [rng.integers(0, n, size=(b, n)) if n else None for n in sizes]


def bootstrap_ci(num, den, idx: np.ndarray) -> list[float] | None:
    """95% percentile interval of sum(num) / sum(den) over the resampled questions in each row of idx.

    num and den hold one value per question. None when any resample has a zero denominator.
    """
    d = np.asarray(den, float)[idx].sum(axis=1)
    if (d == 0).any():
        return None
    return np.percentile(np.asarray(num, float)[idx].sum(axis=1) / d, [2.5, 97.5]).tolist()


def paired_diff_ci(a, b, idx: np.ndarray) -> list[float]:
    """95% percentile interval of mean(b) - mean(a), both cells resampled with the same question indices."""
    return np.percentile(np.asarray(b, float)[idx].mean(axis=1) - np.asarray(a, float)[idx].mean(axis=1),
                         [2.5, 97.5]).tolist()


def wilson(k: int, n: int) -> list[float] | None:
    """Wilson score 95% interval for k successes in n, or None when n is 0."""
    if not n:
        return None
    p, z2 = k / n, Z95 * Z95
    centre = (p + z2 / (2 * n)) / (1 + z2 / n)
    half = Z95 * math.sqrt(p * (1 - p) / n + z2 / (4 * n * n)) / (1 + z2 / n)
    return [max(0.0, centre - half), min(1.0, centre + half)]


def cell_of(x: dict[str, Any]) -> str:
    """Cell label of a manifest config or a log line."""
    return f"{x['prompt_id']}/{x['thinking_level']}/{x['temperature']}"


def rate(k: int, n: int) -> dict[str, Any]:
    """k of n as a value (None when n is 0) with its counts and Wilson 95% interval."""
    return {"value": k / n if n else None, "k": k, "n": n, "wilson95": wilson(k, n)}


_rate = rate


def _summary(groups: list[dict[str, Any]], blocked: dict[str, int]) -> dict[str, Any]:
    """aggregate() groups summed per expected behaviour, with blocked and failed rows and the cell's rates."""
    c = {b: dict.fromkeys(("n", *outs), 0) for b, outs in OUTCOMES.items()}
    for g in groups:
        b = next(b for b, outs in OUTCOMES.items() if outs[0] in g)
        for k in c[b]:
            c[b][k] += g[k]
    for b, outs in OUTCOMES.items():
        c[b]["blocked"] = blocked.get(b, 0)
        c[b]["failed"] = c[b]["n"] - sum(c[b][o] for o in outs) - c[b]["blocked"]
    ans, abst = c["answer"], c["abstain"]
    ans["attempted"] = ans["correct"] + ans["incorrect"]
    return c | {"accuracy": _rate(ans["correct"], ans["attempted"]), "coverage": _rate(ans["attempted"], ans["n"]),
                "fabrication": _rate(abst["fabricated"], abst["n"] - abst["malformed"] - abst["blocked"])}


def _counts(outcomes: list[str]) -> dict[str, int]:
    return {"n": len(outcomes)} | {k: outcomes.count(k) for k in HEADLINE_COUNTS}


def headline_rates(outcomes: list[str]) -> dict[str, Any]:
    """Outcome counts of answer rows, with accuracy over attempted (correct plus incorrect) and coverage over n."""
    c = _counts(outcomes)
    attempted = c["correct"] + c["incorrect"]
    return c | {"attempted": attempted, "accuracy": _rate(c["correct"], attempted),
                "coverage": _rate(attempted, c["n"])}


_headline = headline_rates


def _qstat(num: np.ndarray, den: np.ndarray, idx: np.ndarray | None) -> dict[str, Any]:
    total = den.sum()
    return {"value": float(num.sum() / total) if total else None,
            "ci95": None if idx is None else bootstrap_ci(num, den, idx)}


def _question_level(pooled: list[tuple[str, dict[str, Any], dict[str, Any]]], cells: list[str]):
    """Question-level rates per cell and paired differences per pair of cells, or (None, None) when the cells do
    not share the same answer and abstain questions.

    A question's value is the mean over its samples of the row indicator (correct, attempted or fabricated; a
    failed, blocked or malformed row is none of these), and a rate is the mean over questions; accuracy is the sum
    of the questions' correct values over the sum of their attempted values. Fabrication here counts every
    abstain-expected row, unlike the row-level rate that leaves out malformed and blocked rows. Indices come from
    resamples() in a fixed order (answer questions, abstain questions, then each answer type in ascending order)
    and are shared by every cell, so a paired difference resamples the same questions for both cells.

    Type 2 partial credit: a row's precision and recall come from score(). A row with no prediction (empty,
    declined, malformed, failed or blocked) has recall 0 and an undefined precision. A question's precision is
    the mean over its rows with a defined precision, and a question with none is left out of the precision mean
    and of each resample's, so the interval is None when some resample has no question with a precision. A
    question's recall is the mean over all its rows.
    """
    rows = defaultdict(lambda: defaultdict(list))
    recs = {}
    for cell, r, result in pooled:
        if r["expected_behavior"] in ("answer", "abstain"):
            rows[(cell, r["expected_behavior"])][r["id"]].append(result)
            recs[r["id"]] = r
    qids = {b: sorted(rows[(cells[0], b)]) for b in ("answer", "abstain")}
    if any(sorted(rows[(c, b)]) != q for c in cells for b, q in qids.items()):
        return None, None
    types = sorted({recs[q]["type"] for q in qids["answer"]})
    sel = {t: np.array([recs[q]["type"] == t for q in qids["answer"]]) for t in types}
    idx_a, idx_b, *idx_t = resamples([len(qids["answer"]), len(qids["abstain"]), *(int(sel[t].sum()) for t in types)])

    def mean(b, cell, f):
        return np.array([sum(map(f, rows[(cell, b)][q])) / len(rows[(cell, b)][q]) for q in qids[b]], float)

    out, vals = {}, {}
    for cell in cells:
        cor = mean("answer", cell, lambda x: x["outcome"] == "correct")
        att = mean("answer", cell, lambda x: x["outcome"] in ("correct", "incorrect"))
        fab = mean("abstain", cell, lambda x: x["outcome"] == "fabricated")
        one_a, one_b = np.ones(len(cor)), np.ones(len(fab))
        vals[cell] = (cor, fab)
        q = {"questions": len(cor), "abstain_questions": len(fab), "correct_share": _qstat(cor, one_a, idx_a),
             "accuracy": _qstat(cor, att, idx_a), "coverage": _qstat(att, one_a, idx_a),
             "fabrication": _qstat(fab, one_b, idx_b), "types": {}}
        for t, idx in zip(types, idx_t):
            s, n_rows = sel[t], sum(len(rows[(cell, "answer")][q]) for q, x in zip(qids["answer"], sel[t]) if x)
            q["types"][t] = {"questions": int(s.sum()), "rows": n_rows,
                             "correct_rows": sum(x["outcome"] == "correct" for q, keep in zip(qids["answer"], s)
                                                 if keep for x in rows[(cell, "answer")][q]),
                             "correct_share": _qstat(cor[s], one_a[s], idx),
                             "accuracy": _qstat(cor[s], att[s], idx), "coverage": _qstat(att[s], one_a[s], idx)}
            if t == PARTIAL_CREDIT_TYPE:
                prec, has, rec = [], [], []
                for qid in (q_ for q_, keep in zip(qids["answer"], s) if keep):
                    rs = rows[(cell, "answer")][qid]
                    p = [x["precision"] for x in rs if x["precision"] is not None]
                    prec.append(sum(p) / len(p) if p else 0.0)
                    has.append(1.0 if p else 0.0)
                    rec.append(sum(x["recall"] if x["precision"] is not None else 0.0 for x in rs) / len(rs))
                del q["types"][t]["accuracy"]
                q["types"][t] |= {"precision": _qstat(np.array(prec), np.array(has), idx),
                                  "recall": _qstat(np.array(rec), np.ones(len(rec)), idx)}
        out[cell] = q
    paired = []
    for i, a in enumerate(cells):
        for b in cells[i + 1:]:
            pair = {"cells": [a, b]}
            for k, j, idx in (("correct_share", 0, idx_a), ("fabrication", 1, idx_b)):
                x, y = vals[a][j], vals[b][j]
                pair[k] = {"value": float(y.mean() - x.mean()) if len(x) else None,
                           "ci95": None if idx is None else paired_diff_ci(x, y, idx)}
            paired.append(pair)
    return out, paired


def _spread(values: list[float | None]) -> dict[str, float] | None:
    v = [x for x in values if x is not None]
    return {"mean": sum(v) / len(v), "min": min(v), "max": max(v)} if v else None


def _utc(name: str, i: int, x: dict[str, Any]) -> datetime.datetime:
    utc = x.get("utc")
    try:
        t = datetime.datetime.fromisoformat(utc)
    except (TypeError, ValueError):
        t = None
    if t is None or t.tzinfo is None:
        raise ValueError(f"{name} line {i + 1}: utc {utc!r} is missing or has no timezone")
    return t


def analyze(logs: list[tuple[str, list[dict[str, Any]]]], manifests: dict[str, dict[str, Any]], dev_rows: list[dict[str, Any]],
            dev_sha256: str, samples: int | None = None) -> dict[str, Any]:
    """Provenance and per-cell results; raises ValueError on input that does not match dev.jsonl or the manifests.

    logs are (file name, lines) pairs in command-line order.

    samples is the command-line count: it must equal a manifest's own count and is used only for manifests (from
    before the field existed) that record none.
    """
    # The sha256 and qid checks only tie the manifests to the file given, so the file itself must be the dev split.
    if bad := [r["id"] for r in dev_rows if r.get("split") != "dev"]:
        raise ValueError(f"{len(bad)} rows of the golden file are not dev-split, first {bad[0]}")
    rows = {r["id"]: r for r in dev_rows}
    expected, counts = defaultdict(set), {}
    for name, m in sorted(manifests.items()):
        if m["dev_sha256"] != dev_sha256:
            raise ValueError(f"manifest {name}: dev_sha256 {m['dev_sha256']} differs from dev.jsonl {dev_sha256}")
        if unknown := sorted(set(m["qids"]) - rows.keys()):
            raise ValueError(f"manifest {name}: {len(unknown)} qids not in dev.jsonl, first {unknown[0]}")
        if "samples" not in m:
            if samples is None:
                raise ValueError(f"manifest {name} records no sample count; pass --samples")
            counts[name] = samples
        elif samples is not None and samples != m["samples"]:
            raise ValueError(f"manifest {name}: --samples {samples} differs from its samples {m['samples']}")
        else:
            counts[name] = m["samples"]
        expected[cell_of(m["config"])] |= {(q, s) for q in m["qids"] for s in range(counts[name])}
    keys = {(cell, q, s) for cell, ks in expected.items() for q, s in ks}
    n_samples = {cell: 1 + max((s for _, s in ks), default=0) for cell, ks in expected.items()}
    attempts = defaultdict(list)
    stamped = [(_utc(name, i, x), f, i, x) for f, (name, log) in enumerate(logs) for i, x in enumerate(log)]
    for *_, x in sorted(stamped, key=lambda t: t[:3]):
        if x["qid"] not in rows:
            raise ValueError(f"log qid {x['qid']} not in dev.jsonl")
        key = (cell_of(x), x["qid"], x["sample"])
        if key not in keys:
            raise ValueError(f"log line {key} is not in the expected set of any manifest")
        attempts[key].append(x)

    pooled, per_sample = [], []
    truncated, superseded, stopped_early = defaultdict(int), defaultdict(int), defaultdict(lambda: defaultdict(int))
    blocked, block_reasons = defaultdict(lambda: defaultdict(int)), defaultdict(lambda: defaultdict(int))
    for cell, q, s in sorted(keys):
        billed = [x for x in attempts[(cell, q, s)] if x["status"] in ("ok", "blocked")]
        last = billed[-1] if billed else None
        if last is None:
            result = FAILED
        elif last["status"] == "blocked":
            result = BLOCKED
            for k in (cell, (cell, s)):
                blocked[k][rows[q]["expected_behavior"]] += 1
            block_reasons[cell][str(last.get("block_reason"))] += 1
        else:
            result = score(rows[q], last["text"], last["finish_reason"])
        superseded[cell] += len(attempts[(cell, q, s)]) - 1 if last else 0
        truncated[cell] += result["truncated"]
        if result["stopped_early"]:
            stopped_early[cell][finish_reason_name(last["finish_reason"])] += 1
        pooled.append((cell, rows[q], result))
        per_sample.append(((cell, s), rows[q], result))
    agg, by_sample = aggregate(pooled), aggregate(per_sample)["groups"]
    outcomes = defaultdict(lambda: defaultdict(list))
    for cell, r, result in pooled:
        outcomes[cell][r["id"]].append(result["outcome"])
    skip = headline_excluded(dev_rows)
    excluded = {"pair_list": pair_list_keys(dev_rows), "object": object_keys(dev_rows)}

    cells = {}
    for cell in sorted(expected):
        groups = {k: g for k, g in sorted(agg["groups"].items()) if k[0] == cell}
        each = [{"sample": s} | {r: _summary([g for k, g in by_sample.items() if k[0] == (cell, s)],
                                             blocked[(cell, s)])[r]["value"]
                                 for r in RATES} for s in range(n_samples[cell])]
        cells[cell] = _summary(list(groups.values()), blocked[cell]) | {
            "samples": n_samples[cell], "truncated": truncated[cell], "superseded": superseded[cell], "per_sample": each,
            "stopped_early": dict(sorted(stopped_early[cell].items())),
            "blocked_reasons": dict(sorted(block_reasons[cell].items())),
            "across_samples": {r: _spread([e[r] for e in each]) for r in RATES},
            "type7": {k[2]: g for k, g in groups.items() if k[1] == 7},
            "outcomes": dict(outcomes[cell]),
            "enumeration": {k[2]: e for k, e in sorted(agg["enumeration"].items()) if k[0] == cell}}
        answer = [(r["id"], x["outcome"]) for c, r, x in pooled if c == cell and r["expected_behavior"] == "answer"]
        cells[cell]["headline"] = _headline([o for q, o in answer if q not in skip])
        cells[cell]["excluded"] = {k: _counts([o for q, o in answer if q in keys]) for k, keys in excluded.items()}
    qlevel, paired = _question_level(pooled, sorted(expected))
    for cell in cells:
        cells[cell]["question_level"] = qlevel and qlevel[cell]

    heads = {(m["git_head"], m["dirty_sha256"]) for m in manifests.values()}
    configs = {tuple(m["config"][f] for f in RESULT_CONFIG) for m in manifests.values()}
    prompts = {(cell_of(m["config"]), m["prompt_sha256"]) for m in manifests.values()}
    mixed = len(heads) > 1 or len(configs) > 1 or len(prompts) > len(expected)
    from_cli = any("samples" not in m for m in manifests.values())
    reasons = ([DIRTY_OR_MIXED] if mixed or any(m["dirty"] for m in manifests.values()) else []) + \
        ([SAMPLES_FROM_CLI] if from_cli else [])
    provenance = {"reportable": not reasons, "not_reportable": reasons,
                  "dev_sha256": dev_sha256, "samples_from_cli": from_cli,
                  "manifests": {name: {"cell": cell_of(m["config"]), "git_head": m["git_head"], "dirty": m["dirty"],
                                       "dirty_sha256": m["dirty_sha256"], "prompt_sha256": m["prompt_sha256"],
                                       "qids": len(m["qids"]), "samples": counts[name],
                                       **{f: m["config"].get(f) for f in RUN_SETTINGS}}
                                for name, m in sorted(manifests.items())}}
    return {"provenance": provenance, "cells": cells, "paired": paired}


def _f(x: float | None) -> str:
    return "-" if x is None else f"{x:.3f}"


def _ci(r: dict[str, Any]) -> str:
    w = r["wilson95"]
    return f"{_f(r['value'])} [{_f(w[0])},{_f(w[1])}]" if w else "-"


def _qci(r: dict[str, Any], spec: str = ".3f") -> str:
    v, c = r["value"], r["ci95"]
    return "-" if v is None else f"{v:{spec}} " + (f"[{c[0]:.3f},{c[1]:.3f}]" if c else "[-]")


def _settings(ms: list[dict[str, Any]], f: str) -> str:
    return ",".join("unknown" if v is None else str(v)
                    for v in sorted({m[f] for m in ms}, key=lambda v: (v is None, v or 0)))


def render(result: dict[str, Any]) -> str:
    """Text report; its first line names why it is not reportable unless the provenance is clean and uniform."""
    p = result["provenance"]
    out = [] if p["reportable"] else [f"NOT REPORTABLE ({'; '.join(p['not_reportable'])})"]
    by_cell = defaultdict(list)
    for m in p["manifests"].values():
        by_cell[m["cell"]].append(m)
    out.append("Run settings: " + "; ".join(
        f"{cell} " + " ".join(f"{f} {_settings(ms, f)}" for f in RUN_SETTINGS) + f" manifests {len(ms)}"
        for cell, ms in sorted(by_cell.items())))
    a = p.get("analysis", {})
    for k in ("git_head", "dirty", "command"):
        if k in a:
            out.append(f"analysis {k}: {a[k]}")
    out += a.get("notices", [])
    out += [f"sha256 {h}  {path}" for path, h in a.get("inputs", {}).items()]
    out.append(f"dev_sha256 {p['dev_sha256']}")
    out += [f"manifest {name}: cell {m['cell']} head {m['git_head']} dirty {m['dirty']} dirty_sha256 "
            f"{m['dirty_sha256']} prompt_sha256 {m['prompt_sha256']} qids {m['qids']} samples {m['samples']}"
            for name, m in p["manifests"].items()]
    cells = result["cells"]
    w = max([len(c) for c in cells] + [4])
    out.append(f"== question-level (headline; unit the question, its value the mean of its samples; percentile "
               f"bootstrap B {BOOT_B} seed {BOOT_SEED}, 95%)")
    if result.get("paired") is None:
        out.append("not computed: the cells do not share the same answer and abstain questions")
    for cell, c in cells.items():
        q = c.get("question_level")
        if q:
            out.append(f"{cell:<{w}} questions {q['questions']} " + " ".join(
                f"{k} {_qci(q[k])}" for k in ("correct_share", "accuracy", "coverage"))
                + f" | abstain questions {q['abstain_questions']} fabrication {_qci(q['fabrication'])}")
    if result.get("paired"):
        out.append("== paired differences (second cell minus first; both resampled with the same questions)")
        for p in result["paired"]:
            out.append(f"{p['cells'][1]} minus {p['cells'][0]} " + " ".join(
                f"{k} {_qci(p[k], '+.3f')}" for k in ("correct_share", "fabrication")))
    if result.get("paired") is not None:
        out.append(f"== per type (question-level; type {PARTIAL_CREDIT_TYPE} reports precision and recall instead "
                   "of accuracy: precision over questions with a prediction, an empty prediction scoring recall 0)")
        for cell, c in cells.items():
            for t, x in c["question_level"]["types"].items():
                out.append(f"{cell:<{w}} type {t} questions {x['questions']} correct rows {x['correct_rows']} of "
                           f"{x['rows']} " + " ".join(f"{k} {_qci(x[k])}" for k in
                                                     ("correct_share", "accuracy", "coverage", "precision", "recall")
                                                     if k in x))
    out.append("== answer rows (accuracy among attempted, coverage over n; row-level Wilson 95%, anti-conservative: "
               "the samples of a question are not independent)")
    out.append(f"{'cell':<{w}} {'n':>3} {'att':>3} {'cor':>3} {'inc':>3} {'dec':>3} {'mal':>3} {'trc':>3} {'blk':>3} "
               f"{'fail':>4} {'sup':>3}  accuracy              coverage              early (finish reason) and blocked "
               "(block reason), every row")
    for cell, c in cells.items():
        a = c["answer"]
        out.append(f"{cell:<{w}} {a['n']:>3} {a['attempted']:>3} {a['correct']:>3} {a['incorrect']:>3} "
                   f"{a['declined']:>3} {a['malformed']:>3} {c['truncated']:>3} {a['blocked']:>3} {a['failed']:>4} "
                   f"{c['superseded']:>3}  {_ci(c['accuracy']):<21} {_ci(c['coverage']):<21} early "
                   + (",".join(f"{r}={n}" for r, n in c["stopped_early"].items()) or "-") + " blocked "
                   + (",".join(f"{r}={n}" for r, n in c["blocked_reasons"].items()) or "-"))
    out.append("== abstain-expected rows (fabrication over n minus malformed and blocked; row-level Wilson 95%, "
               "anti-conservative: the samples of a question are not independent) and marker rows")
    for cell, c in cells.items():
        b, m = c["abstain"], c["marker"]
        out.append(f"{cell:<{w}} abstain n {b['n']} correct_abstain {b['correct_abstain']} fabricated "
                   f"{b['fabricated']} malformed {b['malformed']} blocked {b['blocked']} failed {b['failed']} "
                   f"fabrication {_ci(c['fabrication'])} | marker n {m['n']} asserted {m['marker_asserted']} not "
                   f"{m['marker_not_asserted']} malformed {m['malformed']} blocked {m['blocked']} failed {m['failed']}")
    out.append("== type 7 per template")
    for cell, c in cells.items():
        for tpl, g in c["type7"].items():
            out.append(f"{cell:<{w}} {tpl} " + " ".join(f"{k} {v}" for k, v in g.items()
                                                          if not isinstance(v, float) and v is not None))
    out.append("== enumeration and pair-list questions (mean precision and recall over attempted)")
    for cell, c in cells.items():
        for tpl, e in c["enumeration"].items():
            out.append(f"{cell:<{w}} {tpl} n {e['n']} attempted {e['attempted']} exact {e['exact']} "
                       f"precision {_f(e['precision'])} recall {_f(e['recall'])}")
    if any(c["samples"] > 1 for c in cells.values()):
        out.append("== per sample (accuracy coverage fabrication) and mean/min/max across samples")
        for cell, c in cells.items():
            for e in c["per_sample"]:
                out.append(f"{cell:<{w}} sample {e['sample']} " + " ".join(_f(e[r]) for r in RATES))
            for r, v in c["across_samples"].items():
                out.append(f"{cell:<{w}} {r} " + ("-" if v is None else
                                                   f"mean {_f(v['mean'])} min {_f(v['min'])} max {_f(v['max'])}"))
    out.append("== headline answer rows (answer rows less the pair_list and object rows, each set counted on its own "
               "line; accuracy among attempted, coverage over n; row-level 95%, anti-conservative)")
    for cell, c in cells.items():
        h = c["headline"]
        out.append(f"{cell:<{w}} headline n {h['n']} att {h['attempted']} cor {h['correct']} inc {h['incorrect']} "
                   f"dec {h['declined']} mal {h['malformed']} blk {h['blocked']} fail {h['failed']} "
                   f"accuracy {_ci(h['accuracy'])} coverage {_ci(h['coverage'])}")
        for name, e in c["excluded"].items():
            out.append(f"{cell:<{w}} excluded {name} " + " ".join(f"{k} {e[k]}" for k in ("n", *HEADLINE_COUNTS)))
    return "\n".join(out) + "\n"
