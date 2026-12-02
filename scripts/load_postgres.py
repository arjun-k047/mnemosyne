"""Load data/index/documents.jsonl and relationships.jsonl into the mnemosyne schema of mnemosyne-pg.

Run from the repo root with DATABASE_URL exported from the untracked .env:
.venv/bin/python scripts/load_postgres.py [--replace]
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
from mnemosyne.ingest import pg_load  # noqa: E402

SCHEMA = "mnemosyne"
DOCUMENTS = ROOT / "data" / "index" / "documents.jsonl"
RELATIONSHIPS = ROOT / "data" / "index" / "relationships.jsonl"


def run(argv: list[str], url: str, schema: str, documents: Path, relationships: Path) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--replace", action="store_true", help="truncate and reload when the files changed")
    args = parser.parse_args(argv[1:])
    with psycopg.connect(url) as conn:
        status, load_id = pg_load.load(conn, schema, documents, relationships, commit=git_head(),
                                       git_dirty=git_dirty(), command=shlex.join(argv), replace=args.replace)
    print(f"{status} {load_id}")
    return 0


def main() -> int:
    url = os.environ.get("DATABASE_URL")
    if not url:
        sys.exit("DATABASE_URL is not set; export it from the untracked .env")
    return run(sys.argv, url, SCHEMA, DOCUMENTS, RELATIONSHIPS)


if __name__ == "__main__":
    sys.exit(main())
