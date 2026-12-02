"""Load one model's document embeddings into a pgvector table, with one provenance row per load.

Row i of the npy belongs to the i-th doc_id of documents.jsonl in file order; the database is never asked for
the order. The whole load, DDL included, is one transaction. The table carries its primary key and no ANN
index, so a search is an exact scan.
"""

import json
from pathlib import Path
from typing import Any

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg import sql

from mnemosyne.ingest.documents import sha256_file
from mnemosyne.ingest.embed import read_documents
from mnemosyne.ingest.pg_load import LoadError, LoadRefused

TABLES: dict[str, tuple[str, int]] = {"bge": ("embeddings_bge", 384), "qwen3": ("embeddings_qwen3", 1024)}
NORM_RANGE = (0.9999, 1.0001)

DDL = """
CREATE EXTENSION IF NOT EXISTS vector WITH SCHEMA public;
CREATE TABLE IF NOT EXISTS {s}.embedding_loads (
    embedding_load_id bigserial PRIMARY KEY,
    loaded_at timestamptz NOT NULL DEFAULT now(),
    model text NOT NULL,
    table_name text NOT NULL,
    npy_sha256 text NOT NULL,
    npy_bytes bigint NOT NULL,
    sidecar_sha256 text NOT NULL,
    documents_sha256 text NOT NULL,
    doc_ids_sha256 text NOT NULL,
    n_rows int NOT NULL,
    dim int NOT NULL,
    load_id bigint NOT NULL REFERENCES {s}.loads (load_id),
    commit text NOT NULL,
    git_dirty boolean NOT NULL,
    -- From the sidecar: whether the tree that computed the embeddings was dirty.
    sidecar_git_dirty boolean NOT NULL,
    vector_version text NOT NULL,
    command text NOT NULL
);
"""
TABLE_DDL = """
CREATE TABLE IF NOT EXISTS {s}.{t} (
    doc_id text PRIMARY KEY REFERENCES {s}.documents (doc_id),
    embedding public.vector({d}) NOT NULL
);
"""


def verify(npy: Path, sidecar: Path, documents: Path, dim: int) -> tuple[list[str], np.ndarray, dict[str, Any]]:
    """Return (doc ids in file order, vectors, provenance facts); raises LoadError when the npy, its sidecar and
    the documents file disagree, or a row is not a finite unit vector of width dim."""
    meta = json.loads(sidecar.read_text(encoding="utf-8"))
    facts = {"npy_sha256": sha256_file(npy), "npy_bytes": npy.stat().st_size, "sidecar_sha256": sha256_file(sidecar)}
    if facts["npy_sha256"] != meta["npy_sha256"]:
        raise LoadError("npy sha256 differs from the sidecar's")
    ids, _, hashes = read_documents(documents)
    for key in ("documents_sha256", "doc_ids_sha256"):
        if hashes[key] != meta[key]:
            raise LoadError(f"{key} of {documents.name} differs from the sidecar's")
    vectors = np.load(npy)
    if vectors.ndim != 2 or vectors.dtype != np.float32:
        raise LoadError(f"expected a 2-d float32 array, got {vectors.dtype} {vectors.shape}")
    if vectors.shape[0] != len(ids):
        raise LoadError(f"{vectors.shape[0]} rows for {len(ids)} documents")
    if vectors.shape[1] != dim:
        raise LoadError(f"dim {vectors.shape[1]}, expected {dim}")
    if not np.isfinite(vectors).all():
        raise LoadError("non-finite values in the embeddings")
    norms = np.linalg.norm(vectors.astype(np.float64), axis=1)
    if norms.min() < NORM_RANGE[0] or norms.max() > NORM_RANGE[1]:
        raise LoadError(f"row norms span [{norms.min()}, {norms.max()}], outside {list(NORM_RANGE)}")
    return ids, vectors, facts | {"documents_sha256": hashes["documents_sha256"],
                                  "doc_ids_sha256": hashes["doc_ids_sha256"],
                                  "sidecar_git_dirty": bool(meta["git_dirty"])}


def decide(latest: dict[str, Any] | None, npy_sha256: str, n_rows: int, replace: bool) -> str:
    """Return "noop", "load" or "replace" for the model's latest embedding_loads row and the table's row count.

    Raises LoadRefused when the npy or the table disagrees with the latest load and replace is False.
    """
    if latest is not None and latest["npy_sha256"] == npy_sha256 and latest["n_rows"] == n_rows:
        return "noop"
    if latest is None and n_rows == 0:
        return "load"
    if replace:
        return "replace"
    reason = ("the npy differs from the latest load" if latest is not None and latest["npy_sha256"] != npy_sha256
              else f"{n_rows} table rows disagree with the latest load")
    raise LoadRefused(f"refusing to load: {reason}; rerun with --replace to drop and reload the table")


def load(conn: psycopg.Connection, schema: str, model: str, table: str, dim: int, npy: Path, sidecar: Path,
         documents: Path, *, commit: str, git_dirty: bool, command: str, replace: bool) -> tuple[str, int]:
    """Load npy into schema.table; return ("loaded" or "already loaded", embedding_load_id). command holds argv
    only."""
    ids, vectors, facts = verify(npy, sidecar, documents, dim)
    s, t = sql.Identifier(schema), sql.Identifier(table)
    table_ddl = sql.SQL(TABLE_DDL).format(s=s, t=t, d=sql.Literal(dim))
    dicts = conn.cursor(row_factory=psycopg.rows.dict_row)
    with conn.transaction():
        conn.execute(sql.SQL(DDL).format(s=s))
        conn.execute(table_ddl)
        register_vector(conn)
        loads = dicts.execute(sql.SQL("SELECT load_id, documents_sha256 FROM {s}.loads ORDER BY load_id DESC LIMIT 1"
                                      ).format(s=s)).fetchone()
        if loads is None or loads["documents_sha256"] != facts["documents_sha256"]:
            raise LoadError(f"{documents.name} differs from the latest loads row of {schema}")
        db_ids = {d for (d,) in conn.execute(sql.SQL("SELECT doc_id FROM {s}.documents").format(s=s))}
        if db_ids != set(ids):
            raise LoadError(f"doc id set of {documents.name} differs from {schema}.documents"
                            f" ({len(set(ids) - db_ids)} missing there, {len(db_ids - set(ids))} extra there)")
        latest = dicts.execute(sql.SQL("SELECT embedding_load_id, npy_sha256, n_rows FROM {s}.embedding_loads"
                                       " WHERE model = %s ORDER BY embedding_load_id DESC LIMIT 1").format(s=s),
                               [model]).fetchone()
        action = decide(latest, facts["npy_sha256"], row_count(conn, s, t), replace)
        if action == "noop":
            return "already loaded", latest["embedding_load_id"]
        if action == "replace":
            conn.execute(sql.SQL("DROP TABLE {s}.{t}").format(s=s, t=t))
            conn.execute(table_ddl)
        with conn.cursor().copy(sql.SQL("COPY {s}.{t} (doc_id, embedding) FROM STDIN").format(s=s, t=t)) as cp:
            for doc_id, vector in zip(ids, vectors, strict=True):
                cp.write_row((doc_id, vector))
        n_rows = row_count(conn, s, t)
        if n_rows != len(ids):
            raise LoadError(f"{table}: {n_rows} rows in table, {len(ids)} in the npy")
        (version,) = conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()
        (embedding_load_id,) = conn.execute(
            sql.SQL("INSERT INTO {s}.embedding_loads (model, table_name, npy_sha256, npy_bytes, sidecar_sha256,"
                    " documents_sha256, doc_ids_sha256, n_rows, dim, load_id, commit, git_dirty, sidecar_git_dirty,"
                    " vector_version, command) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)"
                    " RETURNING embedding_load_id").format(s=s),
            [model, table, facts["npy_sha256"], facts["npy_bytes"], facts["sidecar_sha256"],
             facts["documents_sha256"], facts["doc_ids_sha256"], n_rows, dim, loads["load_id"], commit, git_dirty,
             facts["sidecar_git_dirty"], version, command]).fetchone()
    return "loaded", embedding_load_id


def row_count(conn: psycopg.Connection, s: sql.Identifier, t: sql.Identifier) -> int:
    return conn.execute(sql.SQL("SELECT count(*) FROM {s}.{t}").format(s=s, t=t)).fetchone()[0]
