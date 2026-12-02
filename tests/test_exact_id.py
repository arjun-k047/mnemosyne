"""Tests for exact-id retrieval: the pure core with a fake lookup, the Postgres lookup, and the run CLI."""

import importlib.util
import os
import secrets
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import psycopg
from psycopg import sql

from mnemosyne.eval.retrieval_run import run
from mnemosyne.ingest import pg_load
from mnemosyne.retrieval.exact_id import pg_lookup, retrieve
from test_pg_load import reachable, write_jsonl

ROOT = Path(__file__).resolve().parents[1]
# scripts/ is not a package, so the script is loaded from its file path.
spec = importlib.util.spec_from_file_location("run_retrieval", ROOT / "scripts" / "run_retrieval.py")
run_retrieval = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_retrieval)

# Synthetic ids and doc_ids; none is taken from a golden row.
FAKE_INDEX = {
    "CVE-2000-0001": ["nvd:CVE-2000-0001", "kev:CVE-2000-0001"],
    "T0001": ["attack:T0001"],
    "T0001.001": ["attack:T0001.001"],
    "CWE-1": ["cwe:CWE-1"],
}


class Recorder:
    """A fake lookup over FAKE_INDEX that records the ids it is asked for."""

    def __init__(self, index=FAKE_INDEX):
        self.index, self.asked = index, []

    def __call__(self, ext_id: str) -> list[str]:
        self.asked.append(ext_id)
        return list(self.index.get(ext_id, []))


class CoreTests(unittest.TestCase):
    def test_cve_returns_kev_then_nvd(self):
        self.assertEqual(retrieve("Is CVE-2000-0001 exploited?", Recorder()),
                         ["kev:CVE-2000-0001", "nvd:CVE-2000-0001"])

    def test_two_ids_keep_query_order(self):
        self.assertEqual(retrieve("CWE-1 and T0001", Recorder()), ["cwe:CWE-1", "attack:T0001"])
        self.assertEqual(retrieve("T0001 and CWE-1", Recorder()), ["attack:T0001", "cwe:CWE-1"])

    def test_unknown_id_gives_nothing(self):
        self.assertEqual(retrieve("What is T0002?", Recorder()), [])
        # An unknown sub-technique of a known parent must not resolve to the parent.
        self.assertEqual(retrieve("What is T0001.002?", Recorder()), [])

    def test_no_id_gives_nothing(self):
        lookup = Recorder()
        self.assertEqual(retrieve("Which group uses spearphishing?", lookup), [])
        self.assertEqual(lookup.asked, [])

    def test_parent_id_does_not_return_its_subtechnique(self):
        self.assertEqual(retrieve("T0001", Recorder()), ["attack:T0001"])
        self.assertEqual(retrieve("T0001.001", Recorder()), ["attack:T0001.001"])

    def test_documents_are_not_repeated(self):
        shared = Recorder({"T0001": ["attack:T0001"], "CWE-1": ["attack:T0001", "cwe:CWE-1"]})
        self.assertEqual(retrieve("T0001, CWE-1, T0001", shared), ["attack:T0001", "cwe:CWE-1"])


class HarnessTests(unittest.TestCase):
    def test_retriever_sees_only_the_query(self):
        lookup = Recorder()
        # Key and gold name other ids; only the id in the query may reach the lookup.
        rows = [{"key": "T0001.001", "type": 3, "group": "3", "query": "Explain T0001.", "gold": ["kev:CVE-2000-0001"]}]
        results = run(lambda q: retrieve(q, lookup), rows, {d: k for k, ds in FAKE_INDEX.items() for d in ds})
        self.assertEqual(lookup.asked, ["T0001"])
        self.assertEqual(results[0]["ranked"], ["attack:T0001"])


SKIP = reachable()


@unittest.skipIf(SKIP is not None, f"integration: {SKIP}")
class PgLookupTests(unittest.TestCase):
    def setUp(self):
        self.schema = "scratch_test_" + secrets.token_hex(4)
        self.conn = psycopg.connect(os.environ["DATABASE_URL"])
        self.addCleanup(self.conn.close)
        self.addCleanup(self.drop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        docs = [{"doc_id": d, "id": k, "type": d.split(":")[0], "text": "t"} for k, ds in FAKE_INDEX.items()
                for d in ds]
        pg_load.load(self.conn, self.schema, write_jsonl(Path(tmp.name) / "d.jsonl", docs),
                     write_jsonl(Path(tmp.name) / "r.jsonl", []), commit="c0", git_dirty=False, command="test",
                     replace=False)

    def drop(self):
        self.conn.rollback()
        with self.conn.transaction():
            self.conn.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(self.schema)))

    def test_lookup_returns_documents_of_exactly_that_id_by_doc_id(self):
        lookup = pg_lookup(self.conn, self.schema)
        self.assertEqual(lookup("CVE-2000-0001"), ["kev:CVE-2000-0001", "nvd:CVE-2000-0001"])
        self.assertEqual(lookup("T0001"), ["attack:T0001"])
        self.assertEqual(lookup("T0002"), [])

    def test_retrieve_through_postgres(self):
        self.assertEqual(retrieve("T0001 or CVE-2000-0001?", pg_lookup(self.conn, self.schema)),
                         ["attack:T0001", "kev:CVE-2000-0001", "nvd:CVE-2000-0001"])


class CliTests(unittest.TestCase):
    def test_refuses_without_database_url(self):
        env = {k: v for k, v in os.environ.items() if k != "DATABASE_URL"}
        with mock.patch.dict(os.environ, env, clear=True), \
                mock.patch.object(run_retrieval.retrieval_run, "load") as load, \
                self.assertRaisesRegex(SystemExit, "DATABASE_URL is not set"):
            run_retrieval.main(["--retriever", "exact-id"])
        load.assert_not_called()


if __name__ == "__main__":
    unittest.main()
