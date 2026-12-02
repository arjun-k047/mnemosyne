"""Tests for the embeddings load: file checks and decide() without a database, then loads into scratch schemas."""

import hashlib
import importlib.util
import json
import os
import secrets
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg import sql

from mnemosyne.ingest import pg_embeddings, pg_load
from mnemosyne.ingest.documents import sha256_file
from test_pg_load import database_url, reachable, write_jsonl

ROOT = Path(__file__).resolve().parents[1]
# scripts/ is not a package, so the script is loaded from its file path.
spec = importlib.util.spec_from_file_location("load_embeddings", ROOT / "scripts" / "load_embeddings.py")
load_embeddings = importlib.util.module_from_spec(spec)
spec.loader.exec_module(load_embeddings)

# File order differs from sorted order, so a mapping that sorts, or trusts the database's order, is caught.
IDS = ["kev:CVE-2000-0003", "attack:T0002", "nvd:CVE-2000-0005", "attack:T0001", "kev:CVE-2000-0004"]
DOCS = [{"doc_id": d, "id": d.split(":")[1], "type": d.split(":")[0], "text": f"text {i}"} for i, d in enumerate(IDS)]
# Unit rows whose float32 values are not exact decimals, so a lossy round trip shows.
VECTORS = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1], [0.6, 0.8, 0], [0, 0.6, -0.8]], dtype=np.float32)
DIM = 3


def write_embeddings(d: Path, documents: Path, vectors: np.ndarray, stem: str, **overrides) -> tuple[Path, Path]:
    """An npy and a sidecar that agree with documents unless overrides say otherwise."""
    npy, js = d / f"{stem}.npy", d / f"{stem}.json"
    np.save(npy, vectors)
    ids = [json.loads(line)["doc_id"] for line in documents.read_text(encoding="utf-8").splitlines()]
    sidecar = {"git_dirty": False, "documents_sha256": sha256_file(documents),
               "doc_ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
               "npy_sha256": sha256_file(npy), "npy_bytes": npy.stat().st_size} | overrides
    js.write_text(json.dumps(sidecar), encoding="utf-8")
    return npy, js


class FileTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.docs = write_jsonl(self.dir / "documents.jsonl", DOCS)

    def verify(self, vectors=VECTORS, dim=DIM, **overrides):
        npy, js = write_embeddings(self.dir, self.docs, vectors, "m", **overrides)
        return pg_embeddings.verify(npy, js, self.docs, dim)

    def test_returns_file_order_ids_vectors_and_hashes(self):
        ids, vectors, facts = self.verify()
        self.assertEqual(ids, IDS)
        self.assertTrue(np.array_equal(vectors, VECTORS))
        sidecar = json.loads((self.dir / "m.json").read_text(encoding="utf-8"))
        self.assertEqual(facts, {"npy_sha256": sidecar["npy_sha256"], "npy_bytes": sidecar["npy_bytes"],
                                 "sidecar_sha256": sha256_file(self.dir / "m.json"),
                                 "documents_sha256": sha256_file(self.docs),
                                 "doc_ids_sha256": sidecar["doc_ids_sha256"], "sidecar_git_dirty": False})

    def test_sidecar_git_dirty_is_reported_not_refused(self):
        self.assertIs(self.verify(git_dirty=True)[2].get("sidecar_git_dirty"), True)

    def test_refusals(self):
        nan = VECTORS.copy()
        nan[2, 1] = np.nan
        cases = [
            ("npy sha256", {"npy_sha256": "0" * 64}),
            ("documents_sha256", {"documents_sha256": "0" * 64}),
            ("doc_ids_sha256", {"doc_ids_sha256": "0" * 64}),
            ("4 rows for 5 documents", {"vectors": VECTORS[:4]}),
            ("dim 3, expected 4", {"dim": 4}),
            ("non-finite", {"vectors": nan}),
            ("norm", {"vectors": VECTORS * np.float32(1.001)}),
            ("norm", {"vectors": VECTORS * np.float32(0.999)}),
        ]
        for message, kwargs in cases:
            with self.subTest(message=message, kwargs=list(kwargs)), \
                    self.assertRaisesRegex(pg_load.LoadError, message):
                self.verify(**kwargs)

    def test_decide(self):
        latest = {"embedding_load_id": 4, "npy_sha256": "a", "n_rows": 5}
        self.assertEqual(pg_embeddings.decide(None, "a", 0, replace=False), "load")
        self.assertEqual(pg_embeddings.decide(latest, "a", 5, replace=False), "noop")
        self.assertEqual(pg_embeddings.decide(latest, "a", 5, replace=True), "noop")
        self.assertEqual(pg_embeddings.decide(latest, "b", 5, replace=True), "replace")
        self.assertEqual(pg_embeddings.decide(latest, "a", 4, replace=True), "replace")
        self.assertEqual(pg_embeddings.decide(None, "a", 1, replace=True), "replace")
        for args in [(latest, "b", 5), (latest, "a", 4), (None, "a", 1)]:
            with self.subTest(args=args), self.assertRaisesRegex(pg_load.LoadRefused, "--replace"):
                pg_embeddings.decide(*args, replace=False)


class ScriptTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        for stem in ("bge-1", "qwen3-1"):
            for ext in (".npy", ".json"):
                (self.dir / f"{stem}{ext}").touch()

    def run_script(self, argv):
        with mock.patch.object(load_embeddings.psycopg, "connect"), \
                mock.patch.object(load_embeddings.pg_embeddings, "load", return_value=("loaded", 7)) as load, \
                mock.patch("builtins.print"):
            load_embeddings.run(argv, os.environ.get("DATABASE_URL"), "s", Path("docs.jsonl"), self.dir)
        load.assert_called_once()
        return load

    def test_passes_the_model_table_dim_pair_and_argv(self):
        load = self.run_script(["scripts/load_embeddings.py", "--model", "qwen3", "--replace"])
        args, kwargs = load.call_args
        self.assertEqual(args[1:], ("s", "qwen3", "embeddings_qwen3", 1024, self.dir / "qwen3-1.npy",
                                    self.dir / "qwen3-1.json", Path("docs.jsonl")))
        self.assertEqual((kwargs["command"], kwargs["replace"]),
                         ("scripts/load_embeddings.py --model qwen3 --replace", True))

    def test_bge_is_384_wide(self):
        args, kwargs = self.run_script(["scripts/load_embeddings.py", "--model", "bge"]).call_args
        self.assertEqual((args[2:5], kwargs["replace"]), (("bge", "embeddings_bge", 384), False))

    def test_more_than_one_npy_for_a_model_is_refused(self):
        (self.dir / "bge-2.npy").touch()
        with self.assertRaisesRegex(SystemExit, "exactly one"):
            self.run_script(["scripts/load_embeddings.py", "--model", "bge"])


SKIP = reachable()


@unittest.skipIf(SKIP is not None, f"integration: {SKIP}")
class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.schema = "scratch_test_" + secrets.token_hex(4)
        self.conn = psycopg.connect(database_url())
        self.addCleanup(self.conn.close)
        self.addCleanup(self.drop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.docs = write_jsonl(self.dir / "documents.jsonl", DOCS)
        rels = write_jsonl(self.dir / "relationships.jsonl", [])
        _, self.load_id = pg_load.load(self.conn, self.schema, self.docs, rels, commit="c0", git_dirty=False,
                                       command="test", replace=False)
        self.npy, self.js = write_embeddings(self.dir, self.docs, VECTORS, "m")

    def drop(self):
        self.conn.rollback()
        with self.conn.transaction():
            self.conn.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(self.schema)))

    def load(self, npy=None, js=None, docs=None, replace=False):
        return pg_embeddings.load(self.conn, self.schema, "m", "embeddings_m", DIM, npy or self.npy, js or self.js,
                                  docs or self.docs, commit="c1", git_dirty=False, command="test", replace=replace)

    def query(self, text: str, params=None) -> list[tuple]:
        return self.conn.execute(sql.SQL(text).format(s=sql.Identifier(self.schema)), params).fetchall()

    def stored(self) -> dict[str, np.ndarray]:
        register_vector(self.conn)
        return {d: v.to_numpy() for d, v in self.query("SELECT doc_id, embedding FROM {s}.embeddings_m")}

    def table_exists(self) -> bool:
        return self.query("SELECT to_regclass(%s) IS NOT NULL", [f"{self.schema}.embeddings_m"])[0][0]

    def provenance(self) -> list[tuple]:
        return self.query("SELECT model, table_name, npy_sha256, npy_bytes, sidecar_sha256, documents_sha256,"
                          " doc_ids_sha256, n_rows, dim, load_id, commit, git_dirty, sidecar_git_dirty,"
                          " vector_version, command FROM {s}.embedding_loads ORDER BY embedding_load_id")

    def test_row_i_lands_on_the_ith_file_doc_id_and_reads_back_exactly(self):
        self.load()
        got = self.stored()
        self.assertEqual(sorted(got), sorted(IDS))
        for i, doc_id in enumerate(IDS):
            with self.subTest(i=i):
                self.assertTrue(np.array_equal(got[doc_id], VECTORS[i]))

    def test_provenance_row(self):
        status, embedding_load_id = self.load()
        self.assertEqual(status, "loaded")
        (version,) = self.conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()
        sidecar = json.loads(self.js.read_text(encoding="utf-8"))
        self.assertEqual(self.provenance(), [(
            "m", "embeddings_m", sidecar["npy_sha256"], sidecar["npy_bytes"], sha256_file(self.js),
            sha256_file(self.docs), sidecar["doc_ids_sha256"], 5, DIM, self.load_id, "c1", False, False, version,
            "test")])
        self.assertEqual(self.query("SELECT embedding_load_id FROM {s}.embedding_loads"), [(embedding_load_id,)])

    def test_sidecar_git_dirty_is_recorded(self):
        npy, js = write_embeddings(self.dir, self.docs, VECTORS, "dirty", git_dirty=True)
        self.load(npy, js)
        self.assertEqual([row[12] for row in self.provenance()], [True])

    def test_table_has_primary_key_foreign_key_and_no_other_index(self):
        self.load()
        indexes = self.query("SELECT indexname FROM pg_indexes WHERE schemaname = %s AND tablename = 'embeddings_m'",
                             [self.schema])
        self.assertEqual(indexes, [("embeddings_m_pkey",)])
        fks = self.query("SELECT pg_get_constraintdef(oid) FROM pg_constraint WHERE contype = 'f'"
                         " AND conrelid = to_regclass(%s)", [f"{self.schema}.embeddings_m"])
        self.assertEqual(fks, [(f"FOREIGN KEY (doc_id) REFERENCES {self.schema}.documents(doc_id)",)])
        types = self.query("SELECT format_type(atttypid, atttypmod), attnotnull FROM pg_attribute"
                           " WHERE attrelid = to_regclass(%s) AND attname = 'embedding'",
                           [f"{self.schema}.embeddings_m"])
        self.assertEqual(types, [("vector(3)", True)])

    def test_second_run_is_a_noop_also_with_replace(self):
        _, first = self.load()
        self.assertEqual(self.load(), ("already loaded", first))
        self.assertEqual(self.load(replace=True), ("already loaded", first))
        self.assertEqual(len(self.provenance()), 1)

    def test_other_npy_refused_without_replace(self):
        self.load()
        npy, js = write_embeddings(self.dir, self.docs, -VECTORS, "other")
        with self.assertRaisesRegex(pg_load.LoadRefused, "--replace"):
            self.load(npy, js)
        self.assertTrue(all(np.array_equal(self.stored()[d], VECTORS[i]) for i, d in enumerate(IDS)))
        self.assertEqual(len(self.provenance()), 1)

    def test_replace_reloads_the_table(self):
        _, first = self.load()
        npy, js = write_embeddings(self.dir, self.docs, -VECTORS, "other")
        status, second = self.load(npy, js, replace=True)
        self.assertEqual(status, "loaded")
        self.assertGreater(second, first)
        got = self.stored()
        self.assertEqual(len(got), 5)
        self.assertTrue(all(np.array_equal(got[d], -VECTORS[i]) for i, d in enumerate(IDS)))
        self.assertEqual([row[2] for row in self.provenance()],
                         [sha256_file(self.npy), sha256_file(npy)])

    def test_row_count_mismatch_after_copy_rolls_back(self):
        real, calls = pg_embeddings.row_count, []

        def short_after_copy(conn, s, t):
            calls.append(t)
            return real(conn, s, t) - (len(calls) == 2)

        with mock.patch.object(pg_embeddings, "row_count", short_after_copy), \
                self.assertRaisesRegex(pg_load.LoadError, "4 rows in table, 5 in the npy"):
            self.load()
        self.assertFalse(self.table_exists())

    def test_documents_differing_from_the_loads_row_refused(self):
        docs = write_jsonl(self.dir / "documents2.jsonl", [{**d, "text": "changed"} for d in DOCS])
        npy, js = write_embeddings(self.dir, docs, VECTORS, "changed")
        with self.assertRaisesRegex(pg_load.LoadError, "loads row"):
            self.load(npy, js, docs)
        self.assertFalse(self.table_exists())

    def test_doc_id_set_differing_from_the_database_refused(self):
        with self.conn.transaction():
            self.query("DELETE FROM {s}.documents WHERE doc_id = %s RETURNING 1", [IDS[2]])
        with self.assertRaisesRegex(pg_load.LoadError, "doc id set"):
            self.load()
        self.assertFalse(self.table_exists())


if __name__ == "__main__":
    unittest.main()
