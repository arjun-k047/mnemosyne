"""Build data/index/documents.jsonl and relationships.jsonl, report token lengths, and write a run log.

Run from the repo root with HF_HUB_OFFLINE=1: .venv/bin/python scripts/build_documents.py
"""

import datetime
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mnemosyne.ingest.documents import build, load_inputs, sha256_file, verify_inputs, write_jsonl  # noqa: E402
from mnemosyne.ingest.ids import IdTable, status  # noqa: E402
from mnemosyne.ingest.tokens import load_cached_tokenizer, token_stats  # noqa: E402

TOKENIZERS = {"qwen3-embedding-0.6b": "Qwen/Qwen3-Embedding-0.6B", "bge-small-en-v1.5": "BAAI/bge-small-en-v1.5"}
EXPECTED_DOCS = {"technique": 227, "sub-technique": 479, "mitigation": 44, "group": 178, "software": 842,
                 "campaign": 57, "tactic": 15, "kev": 1656, "nvd": 1754, "analytic": 1770}
EXPECTED_RELS = {"uses": 18975, "mitigates": 1477, "detects": 703, "subtechnique-of": 479, "attributed-to": 26}
EXPECTED_IDS = {"unique": 4644, "live": 4422, "not_live": 222, "revoked_objects": 157,
                "revoked_hops": {"1": 154, "2": 3}}


def compare(actual: dict, expected: dict) -> dict:
    return {k: {"actual": actual.get(k, 0), "expected": v, "match": actual.get(k, 0) == v} for k, v in expected.items()}


def shown(path: Path) -> str:
    return str(path.relative_to(ROOT)) if path.is_relative_to(ROOT) else str(path)


def git_head() -> str:
    return subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def git_dirty() -> bool:
    """True if a tracked file changed or an untracked file sits under src/, scripts/ or tests/."""
    lines = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, check=True, capture_output=True,
                           text=True).stdout.splitlines()
    # Porcelain quotes paths with unusual characters, so a leading quote is dropped before the prefix check.
    return any(not line.startswith("??") or line[3:].lstrip('"').startswith(("src/", "scripts/", "tests/"))
               for line in lines)


def source_hashes() -> dict[str, str]:
    """sha256 of every file under src/ (bytecode caches excluded) and of this script."""
    files = [p for p in (ROOT / "src").rglob("*") if p.is_file() and "__pycache__" not in p.parts]
    return {shown(p): sha256_file(p) for p in sorted(files + [Path(__file__).resolve()])}


def pytest_counts() -> dict:
    out = subprocess.run([sys.executable, "-m", "pytest", "-q", "tests"], cwd=ROOT, capture_output=True, text=True)
    if not out.stdout.strip():
        raise RuntimeError(f"pytest printed no summary (returncode {out.returncode}): {out.stderr.strip()}")
    summary = out.stdout.strip().splitlines()[-1]
    return {"command": f"{sys.executable} -m pytest -q tests", "returncode": out.returncode, "summary": summary,
            **{k: int(n) for n, k in re.findall(r"(\d+) (passed|failed|skipped|errors?)", summary)}}


def main(input_dir: Path = ROOT, output_dir: Path = ROOT / "data" / "index", log_dir: Path = ROOT / "runs") -> Path:
    """Build from `input_dir` (holding data/manifest.json and data/raw/), write JSONL to `output_dir` and the log to `log_dir`."""
    inputs = verify_inputs(json.loads((input_dir / "data" / "manifest.json").read_bytes()), input_dir)
    bundle, kev, nvd = load_inputs(input_dir)
    docs, rels = build(bundle, kev, nvd)

    outputs = {}
    for name, records in (("documents.jsonl", docs), ("relationships.jsonl", rels)):
        path = output_dir / name
        write_jsonl(path, records)
        outputs[shown(path)] = {"sha256": sha256_file(path), "lines": len(records)}

    table = IdTable.from_bundle(bundle)
    status_counts = table.status_counts()
    hops = table.revoked_hops()
    analytics = [o for o in bundle["objects"] if o["type"] == "x-mitre-analytic"]
    analytic_docs = [d for d in docs if d["type"] == "analytic"]

    tokens = {}
    for label, repo in TOKENIZERS.items():
        tokens[label] = token_stats(docs, load_cached_tokenizer(repo))
    bge_all = tokens["bge-small-en-v1.5"]["all"]

    log = {
        "command": " ".join([Path(sys.executable).name, *sys.argv]),
        "head": git_head(),
        "git_dirty": git_dirty(),
        "source_sha256": source_hashes(),
        "inputs_sha256_verified": inputs,
        "outputs": outputs,
        "ids": {
            "status_counts": dict(status_counts),
            "vs_expected": compare({"unique": sum(status_counts.values()), "live": status_counts["live"],
                                    "not_live": sum(status_counts.values()) - status_counts["live"],
                                    "revoked_objects": sum(hops.values()),
                                    "revoked_hops": {str(k): v for k, v in sorted(hops.items())}}, EXPECTED_IDS),
        },
        "documents_vs_expected": compare(Counter(d["type"] for d in docs), EXPECTED_DOCS),
        "relationships_vs_expected": compare(Counter(r["type"] for r in rels), EXPECTED_RELS),
        "relationships_total": len(rels),
        "relationships_empty_description": dict(sorted(Counter(r["type"] for r in rels if not r["description"]).items())),
        "analytics": {
            "objects_by_status": dict(Counter(status(o) for o in analytics)),
            "documents": len(analytic_docs),
            "without_live_detection_strategy": sorted(d["id"] for d in analytic_docs if d["detection_strategy"] is None),
        },
        "tokens": tokens,
        "tokens_note": "special tokens included; no truncation; nearest-rank percentiles",
        "bge_small_would_cut": {"over_512": bge_all["over_512"], "of": bge_all["n"],
                                "share": round(bge_all["over_512"] / bge_all["n"], 4)},
        "tests": pytest_counts(),
    }
    stamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%SZ")
    log_dir.mkdir(parents=True, exist_ok=True)
    path = log_dir / f"documents-build-{stamp}.json"
    path.write_text(json.dumps(log, indent=1, sort_keys=True) + "\n")
    print(shown(path))
    return path


if __name__ == "__main__":
    main()
