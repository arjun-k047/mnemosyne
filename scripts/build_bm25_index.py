"""Create the pg_textsearch extension and the BM25 index on mnemosyne.documents(text), and record the build.

Run from the repo root with DATABASE_URL exported from the untracked .env:
.venv/bin/python scripts/build_bm25_index.py

Writes a pg-index-build-<utc>.json record to the local run-log directory. A second run creates nothing and records created false. Container memory is
read before and after: memory.peak is the cgroup high-water mark since the container started, not of this build.
"""

import datetime
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import psycopg  # noqa: E402
from psycopg import sql  # noqa: E402

from build_documents import git_dirty, git_head  # noqa: E402
from mnemosyne.ingest import pg_load  # noqa: E402
from mnemosyne.retrieval import bm25  # noqa: E402

SCHEMA = "mnemosyne"
CONTAINER = "mnemosyne-pg"


class BuildRefused(RuntimeError):
    pass


def build(conn: psycopg.Connection, schema: str) -> dict:
    """Ensure the index once the latest load matches the table counts; return what the build depends on."""
    s = sql.Identifier(schema)
    latest = conn.execute(sql.SQL("SELECT documents_sha256, documents_n, relationships_n FROM {}.loads"
                                  " ORDER BY load_id DESC LIMIT 1").format(s)).fetchone()
    if latest is None:
        raise BuildRefused(f"{schema}.loads has no load; run scripts/load_postgres.py first")
    if (counts := pg_load.table_counts(conn, s)) != tuple(latest[1:]):
        raise BuildRefused(f"table counts {counts} differ from the latest load {tuple(latest[1:])}")
    start = time.perf_counter()
    created = bm25.ensure_index(conn, schema)
    seconds = time.perf_counter() - start
    (definition,) = conn.execute("SELECT indexdef FROM pg_indexes WHERE schemaname = %s AND indexname = %s",
                                 [schema, bm25.INDEX]).fetchone()
    (size,) = conn.execute("SELECT pg_relation_size(%s::regclass)", [f"{schema}.{bm25.INDEX}"]).fetchone()
    (mwm,) = conn.execute("SHOW maintenance_work_mem").fetchone()
    return {"documents_sha256": latest[0], "created": created, "ensure_index_seconds": seconds,
            "extensions": bm25.extension_versions(conn), "index_definition": definition, "index_bytes": size,
            "maintenance_work_mem": mwm}


def memory() -> dict:
    def out(*args: str) -> str:
        return subprocess.run(args, check=True, capture_output=True, text=True).stdout.strip()

    return {name: int(out("podman", "exec", CONTAINER, "cat", f"/sys/fs/cgroup/{name}"))
            for name in ("memory.peak", "memory.current")} | {
        "podman_stats_mem_usage": out("podman", "stats", "--no-stream", "--format", "{{.MemUsage}}", CONTAINER)}


def main() -> int:
    url = os.environ.get("DATABASE_URL")
    if not url:
        sys.exit("DATABASE_URL is not set; export it from the untracked .env")
    utc = datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%SZ")
    head = {"command": sys.argv, "commit": git_head(), "git_dirty": git_dirty(), "utc": utc}
    before = memory()
    with psycopg.connect(url, autocommit=True) as conn:
        record = build(conn, SCHEMA)
    record = head | record | {"memory_before": before, "memory_after": memory()}
    out = ROOT / "runs" / f"pg-index-build-{utc}.json"
    with out.open("x", encoding="utf-8") as f:
        f.write(json.dumps(record, indent=2) + "\n")
    print(f"created {record['created']} seconds {record['ensure_index_seconds']:.3f} bytes {record['index_bytes']}")
    print(f"record {out.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
