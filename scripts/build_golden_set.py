"""Build data/golden/dev.jsonl, test.jsonl and manifest.json from the pinned raw sources and index.

Run from the repo root: .venv/bin/python scripts/build_golden_set.py [--seed SEED] [--root DIR] [--out DIR] [--type6]
With --type6 it writes only dev-type6.jsonl and dev-type6.manifest.json, next to an existing golden set.
Aborts with a ValueError if any input hash, line count or expected id count differs.
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from mnemosyne.eval.golden import DEFAULT_SEED, generate, generate_type6, write_outputs, write_type6  # noqa: E402


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", default=DEFAULT_SEED)
    parser.add_argument("--root", type=Path, default=ROOT, help="directory holding data/manifest.json, data/raw, data/index")
    parser.add_argument("--out", type=Path, default=ROOT / "data" / "golden")
    parser.add_argument("--type6", action="store_true",
                        help="build only the type 6 candidate rows; dev.jsonl, test.jsonl and manifest.json stay as they are")
    args = parser.parse_args(argv)
    if args.type6:
        outputs = json.loads((args.out / "manifest.json").read_bytes())["outputs"]
        manifest = write_type6(args.out, *generate_type6(args.root, outputs, args.seed))
        print(json.dumps({"out": str(args.out), "outputs": manifest["outputs"], "pool": manifest["pool"],
                          "excluded_subjects": manifest["excluded_subjects"], "eligible": manifest["eligible"],
                          "strata": manifest["strata"], "tactics": manifest["tactics"]}, indent=1, sort_keys=True))
        return
    records, manifest = generate(args.root, args.seed)
    args.out.mkdir(parents=True, exist_ok=True)
    manifest = write_outputs(args.out, records, manifest)
    print(json.dumps({"out": str(args.out), "counts": manifest["counts"], "outputs": manifest["outputs"],
                      "dropped_total": manifest["dropped_total"]}, indent=1, sort_keys=True))


if __name__ == "__main__":
    main()
