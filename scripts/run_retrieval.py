"""Run a retriever over the dev golden rows and write a run log and summary to the local run-log directory.

Run from the repo root with DATABASE_URL exported from the untracked .env:
.venv/bin/python scripts/run_retrieval.py --retriever exact-id|bm25|dense-bge|dense-qwen3
"""

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import psycopg  # noqa: E402

from mnemosyne.eval import retrieval_run  # noqa: E402
from mnemosyne.retrieval import bm25, dense, exact_id  # noqa: E402


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--retriever", required=True, choices=["exact-id", "bm25", "dense-bge", "dense-qwen3"])
    args = parser.parse_args(argv)
    url = os.environ.get("DATABASE_URL")
    if not url:
        sys.exit("DATABASE_URL is not set; export it from the untracked .env")
    rows, ext_id, hashes = retrieval_run.load()
    with psycopg.connect(url) as conn:
        if args.retriever == "exact-id":
            lookup = exact_id.pg_lookup(conn)
            retriever, tie_rule, extra = (lambda q: exact_id.retrieve(q, lookup)), exact_id.TIE_RULE, None
        elif args.retriever.startswith("dense-"):
            retriever = dense.DenseRetriever(args.retriever.removeprefix("dense-"), conn)
            tie_rule, extra = retriever.tie_rule, retriever.header_extra()
        else:
            search, ties = bm25.pg_search(conn), {}

            def retriever(query: str) -> list[str]:
                ranked = bm25.order(search(query))
                # A tie group at rank KEEP that reaches the last fetched row may continue past the fetch, so the
                # doc_id tie-break saw only part of it.
                ties[query] = (bm25.boundary_tie(ranked), bm25.boundary_tie(ranked) and len(ranked) == bm25.FETCH
                               and ranked[bm25.KEEP][1] == ranked[-1][1])
                return [doc_id for doc_id, _ in ranked[:bm25.KEEP]]

            tie_rule, extra = bm25.TIE_RULE, {"extensions": bm25.extension_versions(conn)}
        results = retrieval_run.run(retriever, rows, ext_id)
        if args.retriever.startswith("dense-"):
            retriever.close()
    if args.retriever == "bm25":
        # Type 6 rows, and only they, carry a stratum.
        for i, name in enumerate(("boundary_ties", "fetch_limit_ties")):
            extra[name] = {f: sum(ties[r["query"]][i] for r in rows if ("stratum" in r) == (f == "type6"))
                           for f in ("dev", "type6")}
        print("boundary ties", extra["boundary_ties"], "fetch-limit ties", extra["fetch_limit_ties"])
    summary = retrieval_run.summarise(results)
    head = retrieval_run.header(args.retriever, tie_rule, hashes, extra=extra)
    log, summary_path = retrieval_run.write_run(head, results, summary)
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
