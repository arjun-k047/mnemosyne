"""Seal reviewed type 6 descriptions by recording the rows file hash in dev-type6.manifest.json.

Run from the repo root:
.venv/bin/python scripts/seal_type6.py --confirm-reviewed [--rows FILE] [--manifest FILE]
Refuses unless every row has a description, the row ids hash to candidate_ids_sha256 and every row passes the
gate and copy check that scripts/check_type6.py runs. On success it adds reviewed_rows_sha256 (sha256 of the rows
file bytes that were checked), described_rows and gate_margin (the TYPE6_GATE_MARGIN the rows passed at) to the
manifest and keeps every other field; the rows file is only read.
Exit codes: 0 sealed, 2 refused.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mnemosyne.eval.golden import TYPE6_GATE_MARGIN, type6_run  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=Path, default=ROOT / "data/golden/dev-type6.jsonl")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/golden/dev-type6.manifest.json")
    parser.add_argument("--confirm-reviewed", action="store_true", help="confirm the row descriptions were reviewed")
    args = parser.parse_args(argv)
    if not args.confirm_reviewed:
        print("refused: pass --confirm-reviewed; the descriptions must have been reviewed by Aju first", file=sys.stderr)
        return 2
    try:
        rows, _, results, rows_sha256 = type6_run(args.rows, args.manifest, ROOT / "data/index")
        if failed := [r["id"] for r in results if r["reasons"]]:
            raise ValueError(f"rows fail the type 6 check: {', '.join(failed)}; scripts/check_type6.py lists reasons")
        manifest = json.loads(args.manifest.read_bytes())
        manifest.update(reviewed_rows_sha256=rows_sha256, described_rows=len(rows), gate_margin=TYPE6_GATE_MARGIN)
        args.manifest.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError) as e:
        # The exception text can name row ids and paths, so only its class is printed.
        print(f"refused: {type(e).__name__} while sealing type 6 rows", file=sys.stderr)
        return 2
    print(f"sealed {len(rows)} rows: reviewed_rows_sha256 {manifest['reviewed_rows_sha256']} in {args.manifest}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
