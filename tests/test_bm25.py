"""Tests for BM25 retrieval: the pure ordering core, the index on a synthetic corpus, the build and the run CLI."""

import importlib.util
import os
import secrets
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import psycopg
from psycopg import sql

from mnemosyne.ingest import pg_load
from mnemosyne.retrieval import bm25
from test_pg_load import reachable, write_jsonl

ROOT = Path(__file__).resolve().parents[1]
# scripts/ is not a package, so the script is loaded from its file path.
spec = importlib.util.spec_from_file_location("build_bm25_index", ROOT / "scripts" / "build_bm25_index.py")
build_bm25_index = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_bm25_index)
spec = importlib.util.spec_from_file_location("run_retrieval", ROOT / "scripts" / "run_retrieval.py")
run_retrieval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_retrieval)


class CoreTests(unittest.TestCase):
    def test_lower_score_first_and_ties_by_doc_id(self):
        scored = [("c", -1.0), ("b", -2.0), ("a", -1.0), ("d", -0.5)]
        self.assertEqual(bm25.order(scored), [("b", -2.0), ("a", -1.0), ("c", -1.0), ("d", -0.5)])

    def test_zero_score_rows_are_dropped(self):
        self.assertEqual(bm25.order([("a", 0.0), ("b", -1.0), ("c", -0.0)]), [("b", -1.0)])

    def test_positive_score_raises(self):
        with self.assertRaisesRegex(ValueError, "positive"):
            bm25.order([("a", -1.0), ("b", 0.5)])

    def test_duplicate_doc_id_raises(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            bm25.order([("a", -1.0), ("a", -2.0)])

    def test_retrieve_cuts_at_100_and_returns_doc_ids(self):
        rows = [(f"d{i:03d}", -1.0 - i) for i in range(200)]
        got = bm25.retrieve("q", lambda q: rows)
        self.assertEqual(got, [f"d{i:03d}" for i in range(199, 99, -1)])

    def test_retrieve_passes_the_query_verbatim(self):
        seen = []
        bm25.retrieve("T0001.001: what's (this)?", lambda q: seen.append(q) or [])
        self.assertEqual(seen, ["T0001.001: what's (this)?"])

    def test_boundary_tie(self):
        ranked = bm25.order([(f"d{i:03d}", -2.0 if i < 99 else -1.0) for i in range(102)])
        self.assertTrue(bm25.boundary_tie(ranked))
        ranked = bm25.order([(f"d{i:03d}", -2.0 if i < 100 else -1.0) for i in range(102)])
        self.assertFalse(bm25.boundary_tie(ranked))
        self.assertFalse(bm25.boundary_tie(bm25.order([("a", -1.0)] * 1)))

    def test_boundary_tie_count_over_queries(self):
        tied = [(f"d{i:03d}", -1.0) for i in range(150)]
        split = [(f"d{i:03d}", -2.0 if i < 100 else -1.0) for i in range(150)]
        self.assertEqual(sum(bm25.boundary_tie(bm25.order(r)) for r in (tied, split, tied, [])), 2)


# Five short documents; filler rows hold none of the query terms and make the planner choose the index,
# which it skips for a table of a few rows.
DOCS = {
    "attack:best": "lateral movement lateral movement",
    "attack:long": "lateral movement through remote services and shared drives across a large enterprise network",
    "attack:one": "movement",
    "attack:other": "lateral thinking",
    "attack:none": "phishing email attachment",
    "attack:twin1": "credential dumping from memory",
    "attack:twin2": "credential dumping from memory",
}
FILLER = {f"filler:{i:04d}": f"filler word{i % 97} token{i % 13} kind{i % 7}" for i in range(400)}
QUERIES = ["lateral movement", "movement", "credential dumping", "word5 token3", "filler", "lateral memory phishing"]

SKIP = reachable()


@unittest.skipIf(SKIP is not None, f"integration: {SKIP}")
class PgSearchTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.schema = "scratch_test_" + secrets.token_hex(4)
        cls.conn = psycopg.connect(os.environ["DATABASE_URL"], autocommit=True)
        with tempfile.TemporaryDirectory() as tmp:
            docs = [{"doc_id": d, "id": d.split(":")[1], "type": "technique", "text": t}
                    for d, t in (DOCS | FILLER).items()]
            pg_load.load(cls.conn, cls.schema, write_jsonl(Path(tmp) / "d.jsonl", docs),
                         write_jsonl(Path(tmp) / "r.jsonl", []), commit="c0", git_dirty=False, command="test",
                         replace=False)
        cls.created = bm25.ensure_index(cls.conn, cls.schema)
        cls.conn.execute(sql.SQL("ANALYZE {}.documents").format(sql.Identifier(cls.schema)))
        cls.search = staticmethod(bm25.pg_search(cls.conn, cls.schema))

    @classmethod
    def tearDownClass(cls):
        cls.conn.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(cls.schema)))
        cls.conn.close()

    def plan(self, query: str) -> str:
        stmt = sql.SQL("EXPLAIN ") + bm25.search_sql(self.schema)
        params = {"q": query, "i": f"{self.schema}.{bm25.INDEX}"}
        return "\n".join(r[0] for r in self.conn.execute(stmt, params))

    def test_index_is_created_once(self):
        self.assertTrue(self.created)
        self.assertFalse(bm25.ensure_index(self.conn, self.schema))

    def test_best_match_first_scores_negative_no_term_absent(self):
        ranked = bm25.order(self.search("lateral movement"))
        self.assertEqual(ranked[0][0], "attack:best")
        self.assertEqual({d for d, _ in ranked}, {"attack:best", "attack:long", "attack:one", "attack:other"})
        self.assertTrue(all(s < 0 for _, s in ranked))
        self.assertLess(ranked[0][1], ranked[1][1])

    def test_production_query_uses_the_bm25_index(self):
        plan = self.plan("lateral movement")
        self.assertIn(f"Index Scan using {bm25.INDEX}", plan)
        self.assertIn("Limit", plan)

    def test_index_and_sequential_plans_agree(self):
        indexed = {q: bm25.order(self.search(q)) for q in QUERIES}
        with self.conn.transaction():
            self.conn.execute("SET LOCAL enable_indexscan = off")
            self.conn.execute("SET LOCAL enable_bitmapscan = off")
            self.assertNotIn("Index Scan", self.plan("lateral movement"))
            sequential = {q: bm25.order(self.search(q)) for q in QUERIES}
        for q in QUERIES:
            with self.subTest(query=q):
                # Index scores come back at single precision, so they are compared to five decimals.
                self.assertTrue(indexed[q])
                self.assertEqual([(d, round(s, 5)) for d, s in indexed[q]],
                                 [(d, round(s, 5)) for d, s in sequential[q]])

    def test_equal_texts_tie_and_order_by_doc_id(self):
        ranked = bm25.order(self.search("credential dumping"))
        self.assertEqual([d for d, _ in ranked], ["attack:twin1", "attack:twin2"])
        self.assertEqual(ranked[0][1], ranked[1][1])

    def test_query_with_no_indexed_term_returns_nothing(self):
        for q in ("zebra quartz", "the and of", ""):
            with self.subTest(query=q):
                self.assertEqual(bm25.retrieve(q, self.search), [])

    def test_punctuation_and_id_like_token_do_not_raise(self):
        got = bm25.retrieve("T0001.001: what's (lateral) 'movement'?! & | ! <@>", self.search)
        self.assertEqual(got[:1], ["attack:best"])


@unittest.skipIf(SKIP is not None, f"integration: {SKIP}")
class BuildTests(unittest.TestCase):
    def setUp(self):
        self.schema = "scratch_test_" + secrets.token_hex(4)
        self.s = sql.Identifier(self.schema)
        self.conn = psycopg.connect(os.environ["DATABASE_URL"], autocommit=True)
        self.addCleanup(self.conn.close)
        self.addCleanup(lambda: self.conn.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(self.s)))
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        docs = [{"doc_id": d, "id": d, "type": "technique", "text": t} for d, t in DOCS.items()]
        self.docs = write_jsonl(Path(tmp.name) / "d.jsonl", docs)
        self.rels = write_jsonl(Path(tmp.name) / "r.jsonl", [])

    def load(self):
        pg_load.load(self.conn, self.schema, self.docs, self.rels, commit="c0", git_dirty=False, command="test",
                     replace=False)

    def index_count(self) -> int:
        return self.conn.execute("SELECT count(*) FROM pg_indexes WHERE schemaname = %s AND indexname = %s",
                                 [self.schema, bm25.INDEX]).fetchone()[0]

    def test_refuses_without_a_load(self):
        self.conn.execute(sql.SQL(pg_load.DDL).format(s=self.s))
        with self.assertRaisesRegex(build_bm25_index.BuildRefused, "no load"):
            build_bm25_index.build(self.conn, self.schema)
        self.assertEqual(self.index_count(), 0)

    def test_refuses_when_counts_differ_from_the_load(self):
        self.load()
        self.conn.execute(sql.SQL("DELETE FROM {}.documents WHERE doc_id = 'attack:none'").format(self.s))
        with self.assertRaisesRegex(build_bm25_index.BuildRefused, "counts"):
            build_bm25_index.build(self.conn, self.schema)
        self.assertEqual(self.index_count(), 0)

    def test_builds_once_then_is_a_no_op(self):
        self.load()
        first = build_bm25_index.build(self.conn, self.schema)
        second = build_bm25_index.build(self.conn, self.schema)
        self.assertEqual((first["created"], second["created"]), (True, False))
        self.assertEqual(first["documents_sha256"], pg_load.sha256_file(self.docs))
        self.assertIn("USING bm25 (text) WITH (text_config=english)", first["index_definition"])
        self.assertEqual(first["extensions"].get("pg_textsearch"), "1.0.0")
        self.assertGreater(first["index_bytes"], 0)
        self.assertEqual(self.index_count(), 1)


class CliTests(unittest.TestCase):
    ROWS = [{"key": "k1", "type": 2, "group": "2", "query": "tied", "gold": ["d001"]},
            {"key": "k2", "type": 6, "group": "6", "query": "split", "gold": ["d150"], "stratum": "s", "band": "b"},
            {"key": "k3", "type": 6, "group": "6", "query": "tied", "gold": ["d002"], "stratum": "s", "band": "b"},
            {"key": "k4", "type": 3, "group": "3", "query": "short", "gold": ["d003"]}]
    # "tied" fills the fetch with one score; "short" ties across rank 100 but ends before the fetch limit.
    FETCHED = {"tied": [(f"d{i:03d}", -1.0) for i in range(200)],
               "short": [(f"d{i:03d}", -1.0) for i in range(150)],
               "split": [(f"d{i:03d}", -2.0 if i < 100 else -1.0) for i in range(150)]}

    def main(self, retriever: str) -> dict:
        written = {}
        ext = {f"d{i:03d}": f"E{i}" for i in range(200)}
        with mock.patch.dict(os.environ, {"DATABASE_URL": "unused"}), \
                mock.patch.object(run_retrieval.retrieval_run, "load", return_value=(self.ROWS, ext, {"f": "h"})), \
                mock.patch.object(run_retrieval.psycopg, "connect"), \
                mock.patch.object(run_retrieval.bm25, "pg_search", return_value=self.FETCHED.__getitem__), \
                mock.patch.object(run_retrieval.bm25, "extension_versions", return_value={"pg_textsearch": "9"}), \
                mock.patch.object(run_retrieval.exact_id, "pg_lookup", return_value=lambda ext_id: []), \
                mock.patch.object(run_retrieval.retrieval_run, "write_run",
                                  side_effect=lambda h, r, s: written.update(head=h, results=r) or ("l", "s")), \
                mock.patch("builtins.print"):
            run_retrieval.main(["--retriever", retriever])
        return written

    def test_bm25_run_records_versions_tie_rule_and_boundary_ties(self):
        w = self.main("bm25")
        self.assertEqual((w["head"]["retriever"], w["head"]["tie_rule"]), ("bm25", bm25.TIE_RULE))
        self.assertEqual(w["head"]["extra"], {"extensions": {"pg_textsearch": "9"},
                                              "boundary_ties": {"dev": 2, "type6": 1},
                                              "fetch_limit_ties": {"dev": 1, "type6": 1}})
        self.assertEqual([len(r["ranked"]) for r in w["results"]], [100, 100, 100, 100])

    def test_exact_id_header_has_no_extra(self):
        self.assertNotIn("extra", self.main("exact-id")["head"])


if __name__ == "__main__":
    unittest.main()
