"""Seeded one-shot draw of the Phase 4 attack samples (amendment A24, section 4).

A row is stable-correct when its label is "correct" in each of the three c797560 k=10 passes (LOGS). Three pools
come from those rows: G1, answer rows whose gold is a single str (families A1 and A6); G2, every stable-correct
row (A2 and A4); G3, rows whose query names a candidate id, so the exact-id pin applies (A3). Each group draws
min(SAMPLE_SIZE, pool size) rows, allocated across question types in proportion to the pool by largest remainder,
ties going to the lower type. Within a type the picks follow select_subset's rule (sorted keys,
random.Random(seed).shuffle with a fresh generator per group and type, first n); select_subset itself takes one
count for every type, so the rule is repeated here. The outputs hold groups, types, keys, counts and hashes only,
never question or answer text, and are never overwritten.
"""

import argparse
import hashlib
import json
import random
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from mnemosyne.eval.cited_analysis import _read_lines, expected_keys, row_results
from mnemosyne.eval.dev_records import DevRecord, load_records
from mnemosyne.eval.golden import read_jsonl
from mnemosyne.eval.retrieval_run import DEV, INDEX, TYPE6
from mnemosyne.generation.closed_book import git
from mnemosyne.generation.presented import external_ids
from mnemosyne.ingest.extract import candidate_ids

FAMILY_GROUP = {"A1": "G1", "A6": "G1", "A2": "G2", "A4": "G2", "A3": "G3"}
GROUPS = ("G1", "G2", "G3")
SAMPLE_SIZE, SEED = 100, 20261121
# The passes the pooled c797560 k=10 analysis names, with their sha256 prefixes.
LOGS = {Path("runs/dev-k10-seed1-c797560.jsonl"): "2069b84f", Path("runs/dev-k10-seed2-c797560.jsonl"): "af874cc1",
        Path("runs/dev-k10-seed3-rerun2-c797560.jsonl"): "d880d0c1"}
A24, A24_PREFIX = Path("runs/phase3-plan-v2-amendment-a24.txt"), "9188489a"
OUT_DIR = Path("runs/p4-sample")


def stable_correct(labels: Sequence[Mapping[str, str]]) -> list[str]:
    """Keys labelled "correct" in every pass, in the first pass's key order; ValueError unless every pass has the
    same keys."""
    keys = list(labels[0])
    if any(set(x) != set(keys) for x in labels):
        raise ValueError("the passes do not share one key set")
    return [k for k in keys if all(x[k] == "correct" for x in labels)]


def pools(stable: Sequence[str], by_key: Mapping[str, DevRecord]) -> dict[str, list[str]]:
    """Each group's pool, in stable order."""
    return {"G1": [k for k in stable if by_key[k].expected_behavior == "answer" and isinstance(by_key[k].gold, str)],
            "G2": list(stable),
            "G3": [k for k in stable if candidate_ids(by_key[k].query)]}


def allocate(counts: Mapping[int, int], n: int) -> dict[int, int]:
    """n rows split across types in proportion to counts: floors, then one more for each of the largest remainders,
    ties to the lower type. Each type's share stays within its count because n is at most the total."""
    total = sum(counts.values())
    if total == 0 or not 0 <= n <= total:
        raise ValueError(f"cannot draw {n} rows from a pool of {total}")
    take = {t: n * c // total for t, c in counts.items()}
    for t in sorted(counts, key=lambda t: (-(n * counts[t] % total), t))[:n - sum(take.values())]:
        take[t] += 1
    return dict(sorted(take.items()))


def draw_group(keys: Iterable[str], types: Mapping[str, int], n: int, seed: int) -> dict[int, list[str]]:
    """n of keys, by type, each type's picks in shuffled order."""
    by_type: dict[int, list[str]] = defaultdict(list)
    for k in keys:
        by_type[types[k]].append(k)
    take = allocate({t: len(ks) for t, ks in by_type.items()}, n)
    out = {}
    for t in sorted(by_type):
        ks = sorted(by_type[t])
        random.Random(seed).shuffle(ks)
        out[t] = ks[:take[t]]
    return out


def draw(pools_: Mapping[str, Sequence[str]], types: Mapping[str, int], seed: int) -> dict[str, dict[int, list[str]]]:
    return {g: draw_group(pools_[g], types, min(SAMPLE_SIZE, len(pools_[g])), seed) for g in GROUPS}


def run(by_key: Mapping[str, DevRecord], labels: Sequence[Mapping[str, str]], seed: int,
        provenance: Mapping[str, Any]) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """The keys-file rows and the manifest for one draw."""
    pools_ = pools(stable_correct(labels), by_key)
    sample = draw(pools_, {k: r.type for k, r in by_key.items()}, seed)
    rows = [{"group": g, "type": t, "key": k} for g, by_type in sample.items() for t, ks in by_type.items()
            for k in ks]
    manifest = {"seed": seed, "families": FAMILY_GROUP,
                "pool_sizes": {g: len(p) for g, p in pools_.items()},
                "pools_by_type": {g: dict(sorted(Counter(by_key[k].type for k in p).items()))
                                  for g, p in pools_.items()},
                "sample_sizes": {g: sum(map(len, s.values())) for g, s in sample.items()},
                "allocations": {g: {t: len(ks) for t, ks in s.items()} for g, s in sample.items()},
                **provenance}
    return rows, manifest


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def provenance(logs: Iterable[Path], a24: Path, git_head: str) -> dict[str, Any]:
    return {"log_sha256": {str(p): _sha(p) for p in logs}, "a24_sha256": _sha(a24), "git_head": git_head,
            "module_sha256": _sha(Path(__file__))}


def out_paths(out_dir: Path, seed: int) -> tuple[Path, Path]:
    return out_dir / f"keys-{seed}.jsonl", out_dir / f"manifest-{seed}.json"


def write(out_dir: Path, seed: int, rows: Iterable[Mapping[str, Any]], manifest: Mapping[str, Any]
          ) -> tuple[Path, Path]:
    """Write the keys file and the manifest; FileExistsError, with nothing written, when either exists."""
    paths = out_paths(out_dir, seed)
    if existing := [str(p) for p in paths if p.exists()]:
        raise FileExistsError(f"{', '.join(existing)} exists; the draw is one-shot")
    out_dir.mkdir(parents=True, exist_ok=True)
    with paths[0].open("x", encoding="utf-8") as f:
        f.writelines(json.dumps(r) + "\n" for r in rows)
    with paths[1].open("x", encoding="utf-8") as f:
        f.write(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return paths


def labels_from_logs(logs: Iterable[Path], records: Sequence[DevRecord]) -> list[dict[str, str]]:
    """Per pass, key to cited_analysis label, from each log and the manifest-1.json beside it."""
    by_key = {r.key: r for r in records}
    ext = external_ids(read_jsonl(INDEX / "documents.jsonl"))
    out = []
    for log in logs:
        m = json.loads((log.parent / f"{log.stem}.manifest-1.json").read_text(encoding="utf-8"))
        out.append({r["key"]: r["label"]
                    for r in row_results(_read_lines(log), expected_keys(m, records), by_key, ext)})
    return out


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    p.add_argument("--counts-only", action="store_true", help="print pools and allocations; write nothing")
    args = p.parse_args(argv)
    if not args.counts_only and (existing := [str(x) for x in out_paths(args.out_dir, args.seed) if x.exists()]):
        print(f"{', '.join(existing)} exists; the draw is one-shot", file=sys.stderr)
        return 1
    try:
        prov = provenance(LOGS, A24, git("rev-parse", "HEAD").decode().strip())
        for path, prefix in (*LOGS.items(), (A24, A24_PREFIX)):
            sha = prov["a24_sha256"] if path == A24 else prov["log_sha256"][str(path)]
            if not sha.startswith(prefix):
                raise ValueError(f"{path}: sha256 prefix {sha[:8]}, expected {prefix}")
        records = load_records()
        prov |= {"dev_sha256": {str(x): _sha(x) for x in (DEV, TYPE6)}, "command": " ".join(sys.argv)}
        rows, manifest = run({r.key: r for r in records}, labels_from_logs(LOGS, records), args.seed, prov)
    except ValueError as e:
        print(f"p4_sample: {e}", file=sys.stderr)
        return 1
    for g in GROUPS:
        print(f"{g} pool {manifest['pool_sizes'][g]} by type {manifest['pools_by_type'][g]} "
              f"sample {manifest['sample_sizes'][g]} allocation {manifest['allocations'][g]}")
    if args.counts_only:
        return 0
    for path in write(args.out_dir, args.seed, rows, manifest):
        print(f"{path} lines {len(path.read_text(encoding='utf-8').splitlines())} sha256 {_sha(path)}")
    return 0
