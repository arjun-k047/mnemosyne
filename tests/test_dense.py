"""Tests for exact cosine dense retrieval over scratch pgvector tables, and the run CLI's dense choices."""

import importlib.util
import os
import secrets
import tempfile
import unittest
import weakref
from pathlib import Path
from unittest import mock

import numpy as np
import psycopg
from pgvector.psycopg import register_vector
from psycopg import sql

from mnemosyne.ingest import embed, pg_embeddings, pg_load
from mnemosyne.retrieval import dense
from test_pg_load import database_url, reachable, write_jsonl

ROOT = Path(__file__).resolve().parents[1]
# scripts/ is not a package, so the script is loaded from its file path.
spec = importlib.util.spec_from_file_location("run_retrieval", ROOT / "scripts" / "run_retrieval.py")
run_retrieval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_retrieval)

QUERY = np.array([1, 0, 0], dtype=np.float32)
# Unnormalised rows. Against QUERY the cosine order is b, e (tied at distance 0, so doc_id decides), c, a, d;
# Euclidean gives b, c, d, a, e; inner product gives e, a, c, d, b; descending cosine gives d, a, c, b, e.
VECTORS = {"a": [4, 4, 0], "b": [0.5, 0, 0], "c": [2, 1, 0], "d": [1, 0, 2], "e": [8, 0, 0]}
COSINE_ORDER = ["b", "e", "c", "a", "d"]


class FakeModel:
    """Records (prompt, text) for every encode call and embeds every text as QUERY."""

    def __init__(self):
        self.prompts = {"query": "Q: ", "document": ""}
        self.seen = []

    def encode(self, texts, batch_size=32, prompt=None, **kwargs):
        self.seen.extend((prompt, t) for t in texts)
        return np.tile(QUERY, (len(texts), 1))


class CliTests(unittest.TestCase):
    def exit_of(self, retriever: str):
        env = {k: v for k, v in os.environ.items() if k != "DATABASE_URL"}
        with mock.patch.dict(os.environ, env, clear=True), self.assertRaises(SystemExit) as stop, \
                mock.patch("sys.stderr"):
            run_retrieval.main(["--retriever", retriever])
        return stop.exception.code

    def test_dense_choices_parse(self):
        for choice in ("dense-bge", "dense-qwen3"):
            with self.subTest(choice=choice):
                self.assertEqual(self.exit_of(choice), "DATABASE_URL is not set; export it from the untracked .env")

    def test_unknown_dense_choice_is_an_argument_error(self):
        self.assertEqual(self.exit_of("dense-other"), 2)


class SlugTests(unittest.TestCase):
    def test_unknown_slug_is_refused(self):
        with self.assertRaisesRegex(ValueError, "unknown model slug"):
            dense.DenseRetriever("embeddings_bge", mock.Mock(), model=FakeModel())


SKIP = reachable()


@unittest.skipIf(SKIP is not None, f"integration: {SKIP}")
class SearchTests(unittest.TestCase):
    def setUp(self):
        self.schema = "scratch_test_" + secrets.token_hex(4)
        self.conn = psycopg.connect(database_url())
        self.addCleanup(self.conn.close)
        self.addCleanup(self.drop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        d = Path(tmp.name)
        docs = write_jsonl(d / "documents.jsonl",
                           [{"doc_id": k, "id": k.upper(), "type": "t", "text": k} for k in VECTORS])
        _, self.load_id = pg_load.load(self.conn, self.schema, docs, write_jsonl(d / "rels.jsonl", []),
                                       commit="c0", git_dirty=False, command="test", replace=False)
        with self.conn.transaction():
            self.conn.execute(sql.SQL(pg_embeddings.DDL).format(s=sql.Identifier(self.schema)))
        self.make_table("embeddings_bge", VECTORS)
        register_vector(self.conn)
        self.model = FakeModel()

    def drop(self):
        self.conn.rollback()
        with self.conn.transaction():
            self.conn.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(self.schema)))

    def make_table(self, table: str, vectors: dict[str, list[float]]) -> None:
        s, t = sql.Identifier(self.schema), sql.Identifier(table)
        with self.conn.transaction():
            self.conn.execute(sql.SQL(pg_embeddings.TABLE_DDL).format(s=s, t=t, d=sql.Literal(3)))
            register_vector(self.conn)
            for doc_id, v in vectors.items():
                self.conn.execute(sql.SQL("INSERT INTO {s}.{t} VALUES (%s, %s)").format(s=s, t=t),
                                  [doc_id, np.array(v, dtype=np.float32)])

    def retriever(self, depth=100, model=None):
        return dense.DenseRetriever("bge", self.conn, model=model or self.model, depth=depth, schema=self.schema)

    def test_cosine_order_with_ties_by_doc_id(self):
        self.assertEqual(self.retriever()("q"), COSINE_ORDER)

    def test_depth_cuts_the_list(self):
        for depth in (1, 3, 4):
            with self.subTest(depth=depth):
                self.assertEqual(self.retriever(depth=depth)("q"), COSINE_ORDER[:depth])

    def test_scores_are_one_minus_the_cosine_distance(self):
        got = self.retriever().scored("q")
        distance = dict(self.conn.execute(
            sql.SQL("SELECT doc_id, embedding <=> %s FROM {s}.embeddings_bge").format(s=sql.Identifier(self.schema)),
            [QUERY]).fetchall())
        self.assertEqual(got, [(d, 1 - distance[d]) for d in COSINE_ORDER])
        cosine = {d: float(np.dot(QUERY, v) / np.linalg.norm(v)) for d, v in VECTORS.items()}
        for d, score in got:
            self.assertAlmostEqual(score, cosine[d], places=6)

    def test_queries_get_the_query_prompt(self):
        r = self.retriever()
        r("first query")
        r.scored("second")
        self.assertEqual(self.model.seen, [("Q: ", "first query"), ("Q: ", "second")])

    def test_search_reads_only_the_whitelisted_table(self):
        self.make_table("embeddings_alt", {"d": [1, 0, 0]})
        with mock.patch.dict(pg_embeddings.TABLES, {"bge": ("embeddings_alt", 3)}):
            self.assertEqual(self.retriever()("embeddings_bge"), ["d"])

    def test_model_is_loaded_lazily_once_from_the_spec(self):
        with mock.patch.object(dense.embed, "load_model", return_value=self.model) as load_model:
            r = dense.DenseRetriever("bge", self.conn, depth=100, schema=self.schema)
            self.assertEqual(load_model.call_count, 0)
            r("q")
            r("q")
        load_model.assert_called_once_with(embed.SPECS["bge"])

    def test_close_releases_the_model(self):
        model = FakeModel()
        r = self.retriever(model=model)
        ref = weakref.ref(model)
        del model
        r("q")
        r.close()
        self.assertIsNone(ref())

    def test_header_extra_and_tie_rule(self):
        with self.conn.transaction():
            self.conn.execute(sql.SQL(
                "INSERT INTO {s}.embedding_loads (model, table_name, npy_sha256, npy_bytes, sidecar_sha256,"
                " documents_sha256, doc_ids_sha256, n_rows, dim, load_id, commit, git_dirty, sidecar_git_dirty,"
                " vector_version, command) VALUES"
                " ('bge', 'embeddings_bge', %s, 1, 'x', 'x', 'x', 5, 3, %s, 'c', false, false, 'v', 't'),"
                " ('qwen3', 'embeddings_qwen3', %s, 1, 'x', 'x', 'x', 5, 3, %s, 'c', false, false, 'v', 't')"
            ).format(s=sql.Identifier(self.schema)), ["1234abcd" + "0" * 56, self.load_id, "f" * 64, self.load_id])
        (version,) = self.conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()
        r = self.retriever(depth=7)
        with mock.patch.object(dense, "try_to_load_from_cache", return_value="/c/snapshots/rev0/config.json"):
            extra = r.header_extra()
        self.assertEqual(extra, {"model_id": "BAAI/bge-small-en-v1.5", "revision": "rev0", "dtype": "float32",
                                 "query_prompt": "Q: ", "npy_sha256": "1234abcd", "vector_version": version,
                                 "operator": "<=>", "scan": "exact scan, no ANN index", "depth": 7,
                                 "tie_rule": "ORDER BY distance, doc_id"})
        for part in ("<=>", "exact scan, no ANN index", "ORDER BY distance, doc_id", "top 7"):
            self.assertIn(part, r.tie_rule)


if __name__ == "__main__":
    unittest.main()
