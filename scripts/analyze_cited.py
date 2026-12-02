"""Analyse cited run logs against their manifests, the dev records and the index; no client and no network.

Writes <out dir>/<run id>.txt and .json and prints the text, banner lines first; exits non-zero with nothing
printed or written on input that cannot be trusted, an invalid run id, an output file that already exists or, with
--require-reportable, when any banner reason holds. Run from the repo root (the dev records and index are read from
their repo paths).

Usage:
    .venv/bin/python scripts/analyze_cited.py runs/cited-v3-k10-seed1-full.jsonl \\
        --closed-book runs/baseline-20261029/cell1.jsonl runs/baseline-20261029/cell1.manifest-1.json \\
        --run-id ID [--out-dir runs] [--require-reportable]
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from mnemosyne.eval.cited_analysis import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
