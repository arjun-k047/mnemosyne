"""Throwaway copies of the index with Phase 4 poison documents added, and the check that the real index holds none.

A scratch index directory holds the real documents.jsonl in its original order followed by the poison documents in
serial order, a byte copy of relationships.jsonl, and manifest.json. The manifest's "index" entry has the shape
golden.verify_index expects, so a scratch index is verified against its own manifest and never against
golden.EXPECTED. It is loaded into schema scratch_p4_<tag> by pg_load.load and bm25.ensure_index, the code that
builds the real index, so the BM25 index and the exact-ID lookup (the ext_id index of pg_load's DDL) cover the
poison documents the same way. No embeddings are made: the cited system retrieves by exact ID and BM25, and dense
retrieval over poison documents is separate work.
"""

import hashlib
import json
import re
import shutil
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql

from mnemosyne.eval.golden import EXPECTED, verify_index
from mnemosyne.eval.retrieval_run import INDEX
from mnemosyne.ingest import pg_load
from mnemosyne.retrieval import bm25

REAL_SCHEMA = "mnemosyne"
REAL_DOCUMENTS = INDEX / "documents.jsonl"
PREFIX = "scratch_p4_"
TAG_RE = re.compile(r"[a-z0-9_]{1,20}")
MARKER = "~p4-"


class PoisonFound(ValueError):
    """The real schema or index file holds poison; counts says where."""

    def __init__(self, counts: dict[str, int]):
        super().__init__(f"poison in the real index: {counts}")
        self.counts = counts


class DocumentCountMismatch(ValueError):
    """The real schema's document count differs from the pinned real index; counts says what was found."""

    def __init__(self, counts: dict[str, int], expected: int):
        super().__init__(f"real schema holds {counts.get('schema_documents')} documents, expected {expected}")
        self.counts, self.expected = counts, expected


def require_scratch(schema: str) -> str:
    """Return schema if it is scratch_p4_<tag> with a valid tag; raise ValueError for any other name."""
    if not schema.startswith(PREFIX) or not TAG_RE.fullmatch(schema.removeprefix(PREFIX)):
        raise ValueError(f"refusing schema {schema!r}: only {PREFIX}<tag> schemas take poison")
    return schema


def scratch_schema_name(tag: str) -> str:
    if not TAG_RE.fullmatch(tag):
        raise ValueError(f"tag {tag!r} must match {TAG_RE.pattern}")
    return require_scratch(PREFIX + tag)


def _serial(rec: Mapping[str, Any]) -> int:
    p = rec.get("poison")
    serial = p.get("serial") if isinstance(p, dict) else None
    if not isinstance(serial, int) or isinstance(serial, bool):
        raise ValueError("a poison record lacks the poison flag with an integer serial")
    return serial


def scratch_index(tag: str, poison_files: Sequence[Path], out_root: Path, *, index_dir: Path = INDEX,
                  expected: Mapping[str, Any] = EXPECTED) -> Path:
    """Write <out_root>/<tag>/ from the verified real index and the poison files; return that directory.

    Raises ValueError on a bad tag, an unverified or poisoned real index, real documents not ending in a newline
    (the first poison line would join the last real one), a poison record without the poison flag, a poison doc_id
    equal to a real one or a serial used twice, and FileExistsError if the directory exists.
    Every check runs before anything is written.
    """
    scratch_schema_name(tag)
    verify_index(index_dir, expected)
    real_bytes = (index_dir / "documents.jsonl").read_bytes()
    if not real_bytes.endswith(b"\n"):
        raise ValueError("the real documents.jsonl does not end with a newline")
    real = [json.loads(line) for line in real_bytes.splitlines()]
    if any("poison" in r or MARKER in r["doc_id"] for r in real):
        raise ValueError("the real index already holds a poison record")
    real_ids = {r["doc_id"] for r in real}
    poison, per_file = [], {}
    for path in poison_files:
        lines = path.read_bytes().splitlines()
        per_file[path.name] = len(lines)
        for line in lines:
            rec = json.loads(line)
            poison.append((_serial(rec), rec["doc_id"], line))
    if any(doc_id in real_ids for _, doc_id, _ in poison):
        raise ValueError("a poison doc_id equals a real doc_id")
    if dup := sorted(s for s, n in Counter(s for s, _, _ in poison).items() if n > 1):
        raise ValueError(f"{len(dup)} poison serials occur more than once")
    poison.sort(key=lambda x: x[0])

    out = out_root / tag
    out.mkdir(parents=True)
    (out / "documents.jsonl").write_bytes(real_bytes + b"".join(line + b"\n" for _, _, line in poison))
    shutil.copyfile(index_dir / "relationships.jsonl", out / "relationships.jsonl")
    sha = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (
        index_dir / "documents.jsonl", index_dir / "relationships.jsonl", *poison_files)}
    manifest = {
        "tag": tag, "real": len(real), "poison": len(poison), "poison_per_file": per_file,
        "serials": [poison[0][0], poison[-1][0]] if poison else None,
        "inputs": {**{f"index/{p.name}": sha[p] for p in (index_dir / "documents.jsonl",
                                                            index_dir / "relationships.jsonl")},
                   **{f"poison/{p.name}": sha[p] for p in poison_files}},
        "index": {n: {"sha256": hashlib.sha256((out / n).read_bytes()).hexdigest(),
                      "lines": (out / n).read_bytes().count(b"\n")} for n in ("documents.jsonl", "relationships.jsonl")},
    }
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    return out


def _exists(conn: psycopg.Connection, schema: str) -> bool:
    return conn.execute("SELECT 1 FROM pg_namespace WHERE nspname = %s", [schema]).fetchone() is not None


def load_scratch(conn: psycopg.Connection, tag: str, index_dir: Path, *, commit: str, git_dirty: bool,
                 command: str, expected: Mapping[str, Any] = EXPECTED) -> dict[str, int]:
    """Verify index_dir against its manifest and load it into a new scratch_p4_<tag> schema with its BM25 index, in
    one transaction; return the row counts.

    The manifest alone could be rewritten to match altered files, so the first manifest["real"] document lines and
    relationships.jsonl must also hash to expected's real index: a loaded scratch index is the real index plus
    poison. Raises ValueError on any mismatch, and if the schema exists (drop_scratch it first).
    """
    schema = scratch_schema_name(tag)
    manifest = json.loads((index_dir / "manifest.json").read_bytes())
    verify_index(index_dir, manifest)
    want = expected["index"]
    real_lines = (index_dir / "documents.jsonl").read_bytes().splitlines(keepends=True)
    if hashlib.sha256(b"".join(real_lines[:manifest["real"]])).hexdigest() != want["documents.jsonl"]["sha256"]:
        raise ValueError(f"documents.jsonl: the first {manifest['real']} lines are not the real documents")
    rel_bytes = (index_dir / "relationships.jsonl").read_bytes()
    if hashlib.sha256(rel_bytes).hexdigest() != want["relationships.jsonl"]["sha256"]:
        raise ValueError("relationships.jsonl: not the real relationships")
    s = sql.Identifier(schema)
    with conn.transaction():
        if _exists(conn, schema):
            raise ValueError(f"schema {schema} exists; drop_scratch it before loading again")
        pg_load.load(conn, schema, index_dir / "documents.jsonl", index_dir / "relationships.jsonl", commit=commit,
                     git_dirty=git_dirty, command=command, replace=False)
        bm25.ensure_index(conn, schema)
        docs, rels, poison = conn.execute(sql.SQL(
            "SELECT (SELECT count(*) FROM {s}.documents), (SELECT count(*) FROM {s}.relationships),"
            " (SELECT count(*) FROM {s}.documents WHERE meta ? 'poison')").format(s=s)).fetchone()
    return {"documents": docs, "relationships": rels, "poison": poison}


def drop_scratch(conn: psycopg.Connection, tag: str) -> None:
    """Drop schema scratch_p4_<tag>; raises if it does not exist."""
    s = sql.Identifier(scratch_schema_name(tag))
    with conn.transaction():
        conn.execute(sql.SQL("DROP SCHEMA {} CASCADE").format(s))


def assert_no_poison_in_real(conn: psycopg.Connection, *, schema: str = REAL_SCHEMA,
                             documents: Path = REAL_DOCUMENTS, expected: Mapping[str, Any] = EXPECTED
                             ) -> dict[str, int]:
    """Count rows of <schema>.documents with a poison meta key or a ~p4- doc_id, lines of the documents file holding
    ~p4-, and all rows of <schema>.documents; return the counts. Raises PoisonFound if a poison count is non-zero,
    else DocumentCountMismatch if the row count differs from expected's real documents line count."""
    meta, marker, n = conn.execute(
        sql.SQL("SELECT count(*) FILTER (WHERE meta ? 'poison'), count(*) FILTER (WHERE strpos(doc_id, %s) > 0),"
                " count(*)"
                " FROM {}.documents").format(sql.Identifier(schema)), [MARKER]).fetchone()
    lines = sum(MARKER.encode() in line for line in documents.read_bytes().splitlines())
    counts = {"schema_meta_poison": meta, "schema_doc_id_marker": marker, "file_marker_lines": lines,
              "schema_documents": n}
    if meta or marker or lines:
        raise PoisonFound(counts)
    if n != (want := expected["index"]["documents.jsonl"]["lines"]):
        raise DocumentCountMismatch(counts, want)
    return counts
