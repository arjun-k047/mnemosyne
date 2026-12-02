"""Dev-only retrieval runs: each dev golden row reaches a retriever as its query string alone, and the doc_ids it
returns are scored against the row's gold documents at document and id level.

Rows come only from the allowlisted files data/golden/dev.jsonl and data/golden/dev-type6.jsonl, each checked
against the sha256 its manifest records (outputs in manifest.json, reviewed_rows_sha256 in dev-type6.manifest.json),
and every row must be in the dev split; any other path is refused before it is opened. The query is the question
for types 1 to 5 and 7 and the description for type 6, whose gold is the technique or sub-technique document of the
row id. Type 1 rows are grouped by whether the extractor's candidate pattern finds an id in the query, type 7 rows
by whether they have gold documents (the revoked rows) or not. Rows with no gold documents are not measurable: they
are counted, never averaged in as zeros.

A retriever is any callable that takes one query string and returns doc_ids in rank order. The harness does not
break ties, so a run records the retriever's tie rule as given.
"""

import datetime
import hashlib
import json
import subprocess
import sys
from collections import defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np

from mnemosyne.eval.analysis import bootstrap_ci, resamples
from mnemosyne.eval.golden import EXPECTED, read_jsonl, verify_index
from mnemosyne.eval.retrieval_metrics import BAND_EDGES, KS, METRICS_VERSION, MRR_K, band, row_metrics, type6_margins
from mnemosyne.ingest.extract import CANDIDATE_RE

DEV = Path("data/golden/dev.jsonl")
TYPE6 = Path("data/golden/dev-type6.jsonl")
GOLDEN_MANIFEST = Path("data/golden/manifest.json")
TYPE6_MANIFEST = Path("data/golden/dev-type6.manifest.json")
INDEX = Path("data/index")
RUNS = Path("runs")
LOGGED_TOP = 100
LEVELS = ("document", "id")


def recorded_sha256() -> dict[Path, str]:
    """The allowed dev row files, resolved, mapped to the sha256 their manifests record."""
    golden = json.loads(GOLDEN_MANIFEST.read_text(encoding="utf-8"))
    type6 = json.loads(TYPE6_MANIFEST.read_text(encoding="utf-8"))
    return {DEV.resolve(): golden["outputs"]["dev.jsonl"]["sha256"], TYPE6.resolve(): type6["reviewed_rows_sha256"]}


def read_dev(path: Path, allowed: dict[Path, str]) -> list[dict[str, Any]]:
    """Rows of an allowed dev file once its sha256 and split checks pass; any other path raises unopened."""
    if (want := allowed.get(path.resolve())) is None:
        raise ValueError(f"{path}: not an allowed dev row file")
    data = path.read_bytes()
    if (got := hashlib.sha256(data).hexdigest()) != want:
        raise ValueError(f"{path}: sha256 {got}, recorded {want}")
    rows = [json.loads(line) for line in data.decode("utf-8").splitlines()]
    # Golden rows (those with a question) must say split "dev"; type 6 rows have no split key, the file is dev-only.
    if bad := sum(r.get("split", None if "question" in r else "dev") != "dev" for r in rows):
        raise ValueError(f"{path}: {bad} rows not in the dev split")
    return rows


def _row(r: dict[str, Any], attack: dict[str, dict[str, Any]]) -> dict[str, Any]:
    if "question" in r:
        query, gold, type_ = r["question"], r["gold_source_doc_ids"], r["type"]
        group = {1: "1-id" if CANDIDATE_RE.search(query) else "1-no-id",
                 7: "7-revoked" if gold else "7-no-gold"}.get(type_, str(type_))
        return {"key": r["id"], "type": type_, "group": group, "query": query, "gold": gold}
    if r["id"] not in attack:
        raise ValueError("a type 6 row id is not a technique or sub-technique document")
    return {"key": r["id"], "type": 6, "group": "6", "query": r["description"], "gold": [attack[r["id"]]["doc_id"]],
            "stratum": r["stratum"]}


def load(paths: Iterable[Path] = (DEV, TYPE6), allowed: dict[Path, str] | None = None, index_dir: Path = INDEX
         ) -> tuple[list[dict[str, Any]], dict[str, str], dict[str, str]]:
    """(rows to run, doc_id to external id, sha256 per input file name); type 6 rows carry their gap band.

    allowed defaults to recorded_sha256(). Every row file passes read_dev before the index is read.
    """
    allowed = recorded_sha256() if allowed is None else allowed
    files = {p: read_dev(p, allowed) for p in paths}
    hashes = {p.name: allowed[p.resolve()] for p in files} | verify_index(index_dir, EXPECTED)
    docs = read_jsonl(index_dir / "documents.jsonl")
    attack = {d["id"]: d for d in docs if d["type"] in ("technique", "sub-technique")}
    rows = [_row(r, attack) for rs in files.values() for r in rs]
    descriptions = {r["key"]: r["query"] for r in rows if r["type"] == 6}
    if descriptions:
        margins = type6_margins(descriptions, {k: d["text"] for k, d in attack.items()})
        for r in rows:
            if r["type"] == 6:
                r["band"] = band(margins[r["key"]])
    return rows, {d["doc_id"]: d["id"] for d in docs}, hashes


def run(retriever: Callable[[str], list[str]], rows: list[dict[str, Any]], ext_id: dict[str, str]
        ) -> list[dict[str, Any]]:
    """Per row: its key, type, group (and band and stratum if any), the ranked doc_ids and metrics per level.

    metrics is None for a row with no gold documents. Raises if a ranked list repeats a doc_id.
    """
    out = []
    for r in rows:
        ranked = list(retriever(r["query"]))
        metrics = {"document": row_metrics(ranked, r["gold"]), "id": row_metrics(ranked, r["gold"], ext_id)}
        out.append({k: r[k] for k in ("key", "type", "group", "band", "stratum") if k in r}
                   | {"ranked": ranked, "metrics": None if metrics["document"] is None else metrics})
    return out


def summarise(results: list[dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per group: row counts, and per level the mean of each metric over measurable rows with a 95% bootstrap interval.

    Type 6 rows are also grouped as "6 band <band>" and "6 stratum <stratum>". Strata hold 4 to 12 rows each and are
    descriptive only, so their ci95 is None. A group with no measurable row has counts only.
    """
    groups = defaultdict(list)
    for r in results:
        groups[r["group"]].append(r)
        for extra in ("band", "stratum"):
            if extra in r:
                groups[f"6 {extra} {r[extra]}"].append(r)
    names = sorted(groups)
    measured = {g: [r["metrics"] for r in groups[g] if r["metrics"] is not None] for g in names}
    # One draw per group from a fresh generator, so a group's interval depends only on its own row count.
    idx = {g: resamples([0 if g.startswith("6 stratum") else len(measured[g])])[0] for g in names}
    out = {}
    for g in names:
        s = {"rows": len(groups[g]), "not_measurable": len(groups[g]) - len(measured[g]),
             "returned_nothing": sum(not r["ranked"] for r in groups[g])}
        for level in LEVELS if measured[g] else ():
            s[level] = {}
            for m in measured[g][0][level]:
                v = np.array([x[level][m] for x in measured[g]])
                s[level][m] = {"value": float(v.mean()),
                               "ci95": None if idx[g] is None else bootstrap_ci(v, np.ones(len(v)), idx[g])}
        out[g] = s
    return out


def header(retriever_name: str, tie_rule: str, hashes: dict[str, str], extra: dict[str, Any] | None = None
           ) -> dict[str, Any]:
    """What a run's numbers depend on; run from the repo root. extra, when given, is kept under the key "extra"."""
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], check=True, capture_output=True, text=True).stdout

    return {"command": sys.argv, "commit": git("rev-parse", "HEAD").strip(),
            "git_dirty": bool(git("status", "--porcelain")), "sha256": hashes, "retriever": retriever_name,
            "tie_rule": tie_rule, "ks": list(KS), "mrr_k": MRR_K, "band_edges": list(BAND_EDGES),
            "metrics_version": METRICS_VERSION, "utc": datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%SZ")
            } | ({"extra": extra} if extra is not None else {})


def write_run(head: dict[str, Any], results: list[dict[str, Any]], summary: dict[str, Any], runs_dir: Path = RUNS,
              prefix: str = "retrieval") -> tuple[Path, Path]:
    """Write <prefix>-<retriever>-<utc>.jsonl (header line, then key, type and top LOGGED_TOP doc_ids per row) and
    a .json summary beside it; an existing file is never overwritten."""
    stem = runs_dir / f"{prefix}-{head['retriever']}-{head['utc']}"
    log, summary_path = Path(f"{stem}.jsonl"), Path(f"{stem}.json")
    with log.open("x", encoding="utf-8") as f, summary_path.open("x", encoding="utf-8") as g:
        f.write(json.dumps({"header": head}) + "\n")
        for r in results:
            f.write(json.dumps({"key": r["key"], "type": r["type"], "ranked": r["ranked"][:LOGGED_TOP]}) + "\n")
        g.write(json.dumps({"header": head, "groups": summary}, indent=2) + "\n")
    return log, summary_path
