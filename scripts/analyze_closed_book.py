"""Analyse closed-book run logs against their manifests and data/golden/dev.jsonl; no client and no network.

Writes <out dir>/closed-book-analysis-<run id>.txt and .json and prints the text. Exits non-zero and writes
nothing on a qid outside dev.jsonl, a golden file with rows outside the dev split, a manifest made against
another dev.jsonl, a log line outside every manifest's expected set, a log line whose utc is missing or has no
timezone, a log line that is not JSON, or a --samples that differs from a manifest's own count. A partial final
line (a write cut short) is ignored and noted in the banner.

Usage:
    .venv/bin/python scripts/analyze_closed_book.py --run-id ID --manifest runs/x.manifest-1.json runs/x.jsonl
"""

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mnemosyne.eval.analysis import analyze, render  # noqa: E402
from mnemosyne.eval.golden import read_jsonl, read_log  # noqa: E402


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, check=True, capture_output=True, text=True).stdout.strip()


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Analyse closed-book run logs against their manifests.")
    p.add_argument("logs", nargs="+", type=Path, help="attempt logs; this order breaks utc ties")
    p.add_argument("--manifest", action="append", type=Path, required=True)
    p.add_argument("--dev", type=Path, default=ROOT / "data" / "golden" / "dev.jsonl")
    p.add_argument("--samples", type=int, help="samples per key; required only for manifests that record none")
    p.add_argument("--run-id", required=True)
    p.add_argument("--out-dir", type=Path, default=ROOT / "runs")
    args = p.parse_args(argv)
    logs, notices = [], []
    try:
        for x in args.logs:
            rows, partial = read_log(x)
            logs.append((str(x), rows))
            if partial:
                notices.append(f"partial final line ignored: {x} line {partial}")
        result = analyze(logs,
                         {str(m): json.loads(m.read_text(encoding="utf-8")) for m in args.manifest},
                         read_jsonl(args.dev), sha(args.dev), args.samples)
    except ValueError as e:
        sys.exit(f"analyze_closed_book: {e}")
    result["provenance"]["analysis"] = {
        "git_head": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain")), "notices": notices,
        "command": " ".join(sys.argv), "inputs": {str(x): sha(x) for x in [*args.logs, *args.manifest]}}
    text = render(result)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    stem = args.out_dir / f"closed-book-analysis-{args.run_id}"
    stem.with_suffix(".txt").write_text(text, encoding="utf-8")
    stem.with_suffix(".json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(text, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
