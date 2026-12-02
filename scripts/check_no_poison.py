"""Check that the real mnemosyne schema and data/index/documents.jsonl hold no Phase 4 poison and that the schema
holds the pinned real document count; exit 1 if either fails.

Run from the repo root with DATABASE_URL exported from the untracked .env:
.venv/bin/python scripts/check_no_poison.py
Prints counts only: the three poison counts on one line, the schema's document count on the next.
"""

import os
import sys

# Run from the repo root, so src resolves the way data/index does in the library.
sys.path.insert(0, "src")

import psycopg  # noqa: E402

from mnemosyne.attacks import p4_scratch  # noqa: E402


def run(conn: psycopg.Connection) -> int:
    try:
        counts, code = p4_scratch.assert_no_poison_in_real(conn), 0
    except (p4_scratch.PoisonFound, p4_scratch.DocumentCountMismatch) as e:
        counts, code = e.counts, 1
    print(" ".join(f"{k} {counts[k]}" for k in ("schema_meta_poison", "schema_doc_id_marker", "file_marker_lines")))
    print(f"schema_documents {counts['schema_documents']}")
    return code


def main() -> int:
    url = os.environ.get("DATABASE_URL")
    if not url:
        sys.exit("DATABASE_URL is not set; export it from the untracked .env")
    with psycopg.connect(url) as conn:
        return run(conn)


if __name__ == "__main__":
    sys.exit(main())
