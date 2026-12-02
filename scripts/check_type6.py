"""Run the type 6 gate and copy check over written descriptions in data/golden/dev-type6.jsonl.

Run from the repo root:
.venv/bin/python scripts/check_type6.py [--rows FILE] [--manifest FILE] [--partial] [--root DIR] [--out FILE]
Reads only; the full failure list goes to --out (default type6-check-<YYYYMMDD>.txt in the local run-log directory).
The row ids must hash to the manifest's candidate_ids_sha256 unless --partial is passed.
Exit codes: 0 every row passes, 1 any row fails, 2 refused (an unreadable rows file or manifest, a line that is not
a JSON object with an id, a row without a description or with one that is not a string, a duplicate id or an id
that is not a technique or sub-technique, row ids that are not the candidate set, the index differs from its
expected hash, or --out cannot be written).
"""

import argparse
import datetime
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mnemosyne.eval.golden import TYPE6_QUOTAS, TYPE6_TEMPLATE, type6_run  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=Path, default=ROOT / "data/golden/dev-type6.jsonl")
    parser.add_argument("--manifest", type=Path, default=ROOT / "data/golden/dev-type6.manifest.json")
    parser.add_argument("--partial", action="store_true", help="check a subset of the candidate rows")
    parser.add_argument("--root", type=Path, default=ROOT, help="directory holding data/index")
    parser.add_argument("--out", type=Path,
                        default=ROOT / "runs" / f"type6-check-{datetime.date.today():%Y%m%d}.txt")
    args = parser.parse_args(argv)
    try:
        rows, index, results, rows_sha256 = type6_run(args.rows, None if args.partial else args.manifest,
                                                      args.root / "data/index", "; pass --partial to check a subset")
        failed = [r for r in results if r["reasons"]]
        header = [f"rows {args.rows} sha256 {rows_sha256}",
                  f"documents.jsonl sha256 {index['documents.jsonl']}", f"{len(failed)} of {len(results)} rows fail"]
        args.out.write_text("\n".join(header + [f"{r['id']}\t{x}" for r in failed for x in r["reasons"]]) + "\n",
                            encoding="utf-8")
    except (OSError, ValueError, KeyError, TypeError) as e:
        # The exception text can name row ids and paths, so only its class is printed.
        print(f"refused: {type(e).__name__} while checking type 6 rows", file=sys.stderr)
        return 2
    if args.partial:
        print(f"partial run: {len(rows)} of {TYPE6_QUOTAS[6][TYPE6_TEMPLATE]} rows")
    print("| id | result | reasons |\n|---|---|---|")
    for r in results:
        print(f"| {r['id']} | {'FAIL' if r['reasons'] else 'PASS'} | {len(r['reasons'])} |")
    print(f"{len(results) - len(failed)} of {len(results)} pass; failures in {args.out}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
