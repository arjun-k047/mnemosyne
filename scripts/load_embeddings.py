"""Load one model's data/embeddings/<slug>-*.npy into its pgvector table in the mnemosyne schema of mnemosyne-pg.

Run from the repo root with DATABASE_URL exported from the untracked .env:
.venv/bin/python scripts/load_embeddings.py --model bge|qwen3 [--replace]
"""

import argparse
import os
import shlex
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import psycopg  # noqa: E402

from build_documents import git_dirty, git_head  # noqa: E402
from mnemosyne.ingest import pg_embeddings  # noqa: E402

SCHEMA = "mnemosyne"
DOCUMENTS = ROOT / "data" / "index" / "documents.jsonl"
EMBEDDINGS = ROOT / "data" / "embeddings"


def run(argv: list[str], url: str, schema: str, documents: Path, embeddings_dir: Path) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", required=True, choices=sorted(pg_embeddings.TABLES))
    parser.add_argument("--replace", action="store_true", help="drop and reload the table when the npy changed")
    args = parser.parse_args(argv[1:])
    found = sorted(embeddings_dir.glob(f"{args.model}-*.npy"))
    if len(found) != 1:
        sys.exit(f"expected exactly one {args.model}-*.npy in {embeddings_dir}, found {len(found)}")
    table, dim = pg_embeddings.TABLES[args.model]
    with psycopg.connect(url) as conn:
        status, load_id = pg_embeddings.load(conn, schema, args.model, table, dim, found[0],
                                             found[0].with_suffix(".json"), documents, commit=git_head(),
                                             git_dirty=git_dirty(), command=shlex.join(argv), replace=args.replace)
    print(f"{status} {load_id}")
    return 0


def main() -> int:
    url = os.environ.get("DATABASE_URL")
    if not url:
        sys.exit("DATABASE_URL is not set; export it from the untracked .env")
    return run(sys.argv, url, SCHEMA, DOCUMENTS, EMBEDDINGS)


if __name__ == "__main__":
    sys.exit(main())
