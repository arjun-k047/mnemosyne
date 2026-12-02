"""Fuse logged retrieval rankings of the dev golden rows offline and write a run log and summary to the local run-log directory.

Run from the repo root; no database is used:
.venv/bin/python scripts/run_fusion.py --variant <name> --exact-id-log <exact-id run log>.jsonl

A run log stores each row's key and ranked doc_ids but not its query, so each logged list is matched to its
allowlisted row by position, after checking that the log's row keys equal the rows' keys in order.
"""

import argparse
import hashlib
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mnemosyne.eval import retrieval_run  # noqa: E402
from mnemosyne.retrieval.fusion import TIE_RULE, fuse  # noqa: E402

K0, DEPTH = 60, 100
THREE = ("bm25", "dense-bge", "dense-qwen3")
# Logs every fusion variant reads, with the sha256 prefixes they had when the fusion design was fixed.
INPUTS = {"bm25": (Path("runs/retrieval-bm25-20261107T155556Z.jsonl"), "da1efde7"),
          "dense-bge": (Path("runs/retrieval-dense-bge-20261108T082202Z.jsonl"), "3a48bf13"),
          "dense-qwen3": (Path("runs/retrieval-dense-qwen3-20261108T082256Z.jsonl"), "4d1c439d")}
# variant: (exact-id documents pinned, lists fused, pinned documents ordered by score)
VARIANTS = {"fuse-primary": (True, THREE, False),
            "fuse-pin-bm25": (True, ("bm25",), False),
            "fuse-pin-bm25-qwen3": (True, ("bm25", "dense-qwen3"), False),
            "fuse-pin-bm25-bge": (True, ("bm25", "dense-bge"), False),
            "fuse-rrf3-unpinned": (False, THREE, False),
            "fuse-pin-rrf3-scored": (True, THREE, True)}
# An unpinned variant fuses with an empty pinned list, so its header must not claim exact-id pinning.
UNPINNED_TIE_RULE = TIE_RULE.removesuffix(" exact-id documents pinned first") + " no exact-id documents pinned"


def read_ranked(path: Path, prefix: str | None, keys: list[str]) -> tuple[list[list[str]], str]:
    """(ranked doc_ids per row, sha256) of a run log; raises if the sha256 does not start with prefix (when given)
    or the log's row keys are not keys in order."""
    data = path.read_bytes()
    sha = hashlib.sha256(data).hexdigest()
    if prefix is not None and not sha.startswith(prefix):
        raise ValueError(f"{path}: sha256 prefix {sha[:8]}, expected {prefix}")
    records = [json.loads(line) for line in data.decode("utf-8").splitlines()]
    if "header" not in records[0]:
        raise ValueError(f"{path}: first line is not a run log header")
    if [r["key"] for r in records[1:]] != keys:
        raise ValueError(f"{path}: row keys do not match the allowlisted rows in order")
    return [r["ranked"] for r in records[1:]], sha


def main(argv: list[str], inputs: dict[str, tuple[Path, str]] = INPUTS,
         load: Callable[[], tuple[list[dict[str, Any]], dict[str, str], dict[str, str]]] = retrieval_run.load,
         runs_dir: Path = retrieval_run.RUNS) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--variant", required=True, choices=list(VARIANTS))
    parser.add_argument("--exact-id-log", required=True, type=Path)
    args = parser.parse_args(argv)
    pinned_on, names, by_score = VARIANTS[args.variant]
    rows, ext_id, hashes = load()
    keys = [r["key"] for r in rows]
    logs, used = {}, {}
    for name in names:
        path, prefix = inputs[name]
        logs[name], sha = read_ranked(path, prefix, keys)
        used[name] = {"path": str(path), "sha256": sha}
    if pinned_on:
        pinned, sha = read_ranked(args.exact_id_log, None, keys)
        used["exact-id"] = {"path": str(args.exact_id_log), "sha256": sha}
    else:
        pinned = [[] for _ in rows]
    fused = iter([fuse(pinned[i], [logs[n][i] for n in names], K0, DEPTH, by_score) for i in range(len(rows))])
    # run hands the retriever rows in order, so the i-th call takes the i-th fused list.
    results = retrieval_run.run(lambda query: next(fused), rows, ext_id)
    summary = retrieval_run.summarise(results)
    tie_rule = TIE_RULE if pinned_on else UNPINNED_TIE_RULE
    extra = {"variant": args.variant, "inputs": used, "k0": K0, "depth": DEPTH, "pinned_ordered_by_score": by_score,
             "tie_rule": tie_rule, "pinned": pinned_on}
    head = retrieval_run.header(args.variant, tie_rule, hashes, extra=extra)
    log, summary_path = retrieval_run.write_run(head, results, summary, runs_dir)
    print(f"commit {head['commit']} git_dirty {head['git_dirty']}")
    print(f"log {log}\nsummary {summary_path}")
    # Group names are type, band and stratum labels; values are counts and point estimates only.
    for group, s in summary.items():
        print(group, {k: s[k] for k in ("rows", "not_measurable", "returned_nothing")})
        for level in retrieval_run.LEVELS:
            if level in s:
                print(f"  {level}", {m: round(v["value"], 4) for m, v in s[level].items()})
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
