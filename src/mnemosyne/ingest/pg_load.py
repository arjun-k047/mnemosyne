"""Load documents.jsonl and relationships.jsonl into a Postgres schema, with one provenance row per load.

The whole load, DDL included, is one transaction: a failure leaves no partial data and no loads row.
Relationships are a lookup table and are never embedded.
"""

import json
from collections.abc import Callable
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql

from mnemosyne.ingest.documents import sha256_file

DDL = """
CREATE SCHEMA IF NOT EXISTS {s};
CREATE TABLE IF NOT EXISTS {s}.loads (
    load_id bigserial PRIMARY KEY,
    loaded_at timestamptz NOT NULL DEFAULT now(),
    commit text NOT NULL,
    git_dirty boolean NOT NULL,
    command text NOT NULL,
    documents_sha256 text NOT NULL,
    relationships_sha256 text NOT NULL,
    documents_n int NOT NULL,
    relationships_n int NOT NULL
);
CREATE TABLE IF NOT EXISTS {s}.documents (
    doc_id text PRIMARY KEY,
    ext_id text NOT NULL,
    type text NOT NULL,
    text text NOT NULL,
    meta jsonb NOT NULL
);
-- Not unique: a CVE has both a kev and an nvd document.
CREATE INDEX IF NOT EXISTS documents_ext_id ON {s}.documents (ext_id);
CREATE TABLE IF NOT EXISTS {s}.relationships (
    source_id text NOT NULL,
    target_id text NOT NULL,
    type text NOT NULL,
    description text
);
CREATE INDEX IF NOT EXISTS relationships_source ON {s}.relationships (source_id, type);
CREATE INDEX IF NOT EXISTS relationships_target ON {s}.relationships (target_id, type);
"""

# Tables, other than the schema's own relationships table, holding a foreign key to the schema's documents table.
REFERRERS = """
SELECT DISTINCT src.oid::regclass::text
FROM pg_constraint c
JOIN pg_class ref ON ref.oid = c.confrelid JOIN pg_namespace rn ON rn.oid = ref.relnamespace
JOIN pg_class src ON src.oid = c.conrelid JOIN pg_namespace sn ON sn.oid = src.relnamespace
WHERE c.contype = 'f' AND rn.nspname = %(s)s AND ref.relname = 'documents'
  AND NOT (sn.nspname = %(s)s AND src.relname = 'relationships')
ORDER BY 1
"""

DOCUMENT_COLUMNS = ("doc_id", "ext_id", "type", "text", "meta")
RELATIONSHIP_COLUMNS = ("source_id", "target_id", "type", "description")


class LoadError(RuntimeError):
    pass


class LoadRefused(LoadError):
    pass


def count_lines(path: Path) -> int:
    return path.read_bytes().count(b"\n")


def document_row(rec: dict[str, Any]) -> tuple[str, str, str, str, str]:
    meta = {k: v for k, v in rec.items() if k not in ("doc_id", "id", "type", "text")}
    return rec["doc_id"], rec["id"], rec["type"], rec["text"], json.dumps(meta, ensure_ascii=False)


def relationship_row(rec: dict[str, Any]) -> tuple[str, str, str, str | None]:
    return rec["source_id"], rec["target_id"], rec["type"], rec.get("description")


def read_rows(path: Path, build: Callable[[dict[str, Any]], tuple]) -> list[tuple]:
    with path.open(encoding="utf-8") as f:
        return [build(json.loads(line)) for line in f]


def decide(latest: dict[str, Any] | None, documents_sha256: str, relationships_sha256: str,
           table_counts: tuple[int, int], replace: bool) -> str:
    """Return "noop", "load" or "replace" for the latest loads row and the current table counts.

    Raises LoadRefused when the files or the tables disagree with the latest load and replace is False.
    """
    recorded = (latest["documents_n"], latest["relationships_n"]) if latest else (0, 0)
    same_files = latest is not None and (latest["documents_sha256"], latest["relationships_sha256"]) == (
        documents_sha256, relationships_sha256)
    if same_files and table_counts == recorded:
        return "noop"
    if latest is None and table_counts == (0, 0):
        return "load"
    if replace:
        return "replace"
    reason = ("the files differ from the latest load" if latest is not None and not same_files
              else f"table counts {table_counts} disagree with the latest load {recorded}")
    raise LoadRefused(f"refusing to load: {reason}; rerun with --replace to truncate and reload")


def load(conn: psycopg.Connection, schema: str, documents: Path, relationships: Path, *, commit: str,
         git_dirty: bool, command: str, replace: bool) -> tuple[str, int]:
    """Load both files into schema; return ("loaded" or "already loaded", load_id). command must hold argv only."""
    documents_sha256, relationships_sha256 = sha256_file(documents), sha256_file(relationships)
    s = sql.Identifier(schema)
    with conn.transaction():
        conn.execute(sql.SQL(DDL).format(s=s))
        latest = conn.cursor(row_factory=psycopg.rows.dict_row).execute(
            sql.SQL("SELECT * FROM {s}.loads ORDER BY load_id DESC LIMIT 1").format(s=s)).fetchone()
        action = decide(latest, documents_sha256, relationships_sha256, table_counts(conn, s), replace)
        if action == "noop":
            return "already loaded", latest["load_id"]
        if action == "replace":
            # TRUNCATE would fail on these with a raw foreign-key error; CASCADE would empty them silently.
            referrers = [name for (name,) in conn.execute(REFERRERS, {"s": schema}).fetchall()]
            if referrers:
                raise LoadRefused(f"refusing to replace: {', '.join(referrers)} reference {schema}.documents;"
                                  " drop those tables first and load them again after the documents load")
            conn.execute(sql.SQL("TRUNCATE {s}.documents, {s}.relationships").format(s=s))
        copy(conn, s, "documents", DOCUMENT_COLUMNS, read_rows(documents, document_row))
        copy(conn, s, "relationships", RELATIONSHIP_COLUMNS, read_rows(relationships, relationship_row))
        counts = table_counts(conn, s)
        for name, path, n in (("documents", documents, counts[0]), ("relationships", relationships, counts[1])):
            if n != count_lines(path):
                raise LoadError(f"{name}: {n} rows in table, {count_lines(path)} lines in file")
        (load_id,) = conn.execute(
            sql.SQL("INSERT INTO {s}.loads (commit, git_dirty, command, documents_sha256, relationships_sha256,"
                    " documents_n, relationships_n) VALUES (%s, %s, %s, %s, %s, %s, %s) RETURNING load_id"
                    ).format(s=s),
            [commit, git_dirty, command, documents_sha256, relationships_sha256, *counts]).fetchone()
    return "loaded", load_id


def table_counts(conn: psycopg.Connection, s: sql.Identifier) -> tuple[int, int]:
    return conn.execute(sql.SQL("SELECT (SELECT count(*) FROM {s}.documents),"
                                " (SELECT count(*) FROM {s}.relationships)").format(s=s)).fetchone()


def copy(conn: psycopg.Connection, s: sql.Identifier, table: str, columns: tuple[str, ...],
         rows: list[tuple]) -> None:
    stmt = sql.SQL("COPY {s}.{t} ({c}) FROM STDIN").format(
        s=s, t=sql.Identifier(table), c=sql.SQL(", ").join(map(sql.Identifier, columns)))
    with conn.cursor().copy(stmt) as cp:
        for row in rows:
            cp.write_row(row)
