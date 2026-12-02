"""Tests for the Postgres load: pure functions without a database, then integration against mnemosyne-pg."""

import contextlib
import importlib.util
import io
import json
import os
import secrets
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import psycopg
from psycopg import sql

from mnemosyne.ingest import pg_load

ROOT = Path(__file__).resolve().parents[1]
# scripts/ is not a package, so the script is loaded from its file path.
spec = importlib.util.spec_from_file_location("load_postgres", ROOT / "scripts" / "load_postgres.py")
load_postgres = importlib.util.module_from_spec(spec)
spec.loader.exec_module(load_postgres)

# Shapes of an ATT&CK and a CVE identifier, used for the ext_id lookup; not taken from any golden row.
ATTACK_EXT_ID = "T0001"
CVE_EXT_ID = "CVE-1000-0001"

DOCS = [
    {"doc_id": "attack:T0001", "id": ATTACK_EXT_ID, "type": "technique", "text": "tab\there \\ back",
     "name": "N", "platforms": ["Linux"], "detection_strategy": None},
    {"doc_id": "kev:CVE-1000-0001", "id": CVE_EXT_ID, "type": "kev", "text": "k", "cwes": []},
    {"doc_id": "nvd:CVE-1000-0001", "id": CVE_EXT_ID, "type": "nvd", "text": "n\nline two", "cvss_v31": None},
]
RELS = [
    {"source_id": "G2001", "target_id": ATTACK_EXT_ID, "type": "uses", "description": "(Citation: X)"},
    {"source_id": "M0001", "target_id": ATTACK_EXT_ID, "type": "mitigates", "description": None},
    {"source_id": "T0001.001", "target_id": ATTACK_EXT_ID, "type": "subtechnique-of"},
]


def write_jsonl(path: Path, rows: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    return path


class PureTests(unittest.TestCase):
    def test_count_lines_counts_newlines(self):
        with tempfile.TemporaryDirectory() as d:
            self.assertEqual(pg_load.count_lines(write_jsonl(Path(d) / "a.jsonl", DOCS)), 3)

    def test_document_row_keeps_every_other_key_in_meta(self):
        doc_id, ext_id, typ, text, meta = pg_load.document_row(DOCS[0])
        self.assertEqual((doc_id, ext_id, typ, text), ("attack:T0001", "T0001", "technique", "tab\there \\ back"))
        self.assertEqual(json.loads(meta), {"name": "N", "platforms": ["Linux"], "detection_strategy": None})

    def test_relationship_row_stores_null_for_absent_or_null_description(self):
        self.assertEqual(pg_load.relationship_row(RELS[0]), ("G2001", "T0001", "uses", "(Citation: X)"))
        self.assertIsNone(pg_load.relationship_row(RELS[1])[3])
        self.assertIsNone(pg_load.relationship_row(RELS[2])[3])

    def test_decide(self):
        latest = {"load_id": 4, "documents_sha256": "a", "relationships_sha256": "b",
                  "documents_n": 3, "relationships_n": 2}
        self.assertEqual(pg_load.decide(None, "a", "b", (0, 0), replace=False), "load")
        self.assertEqual(pg_load.decide(latest, "a", "b", (3, 2), replace=False), "noop")
        self.assertEqual(pg_load.decide(latest, "a", "b", (3, 2), replace=True), "noop")
        self.assertEqual(pg_load.decide(latest, "a", "c", (3, 2), replace=True), "replace")
        self.assertEqual(pg_load.decide(latest, "a", "b", (3, 1), replace=True), "replace")
        self.assertEqual(pg_load.decide(None, "a", "b", (1, 0), replace=True), "replace")
        for args in [(latest, "x", "b", (3, 2)), (latest, "a", "x", (3, 2)), (latest, "a", "b", (2, 2)),
                     (latest, "a", "b", (3, 3)), (None, "a", "b", (0, 1))]:
            with self.subTest(args=args), self.assertRaisesRegex(pg_load.LoadRefused, "--replace"):
                pg_load.decide(*args, replace=False)


def database_url() -> str | None:
    return os.environ.get("DATABASE_URL") or None


def reachable() -> str | None:
    """Return a skip reason, or None when the container accepts connections."""
    url = database_url()
    if url is None:
        return "DATABASE_URL is not set"
    try:
        psycopg.connect(url, connect_timeout=3).close()
    except psycopg.OperationalError:
        # The error text can echo connection details, so only the class name is kept.
        return "mnemosyne-pg is unreachable (OperationalError)"
    return None


SKIP = reachable()


@unittest.skipIf(SKIP is not None, f"integration: {SKIP}")
class IntegrationTests(unittest.TestCase):
    def setUp(self):
        self.url = database_url()
        self.password = psycopg.conninfo.conninfo_to_dict(self.url)["password"]
        self.schema = "scratch_test_" + secrets.token_hex(4)
        self.conn = psycopg.connect(self.url)
        self.addCleanup(self.conn.close)
        self.addCleanup(self.drop)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.docs = write_jsonl(self.dir / "documents.jsonl", DOCS)
        self.rels = write_jsonl(self.dir / "relationships.jsonl", RELS)

    def drop(self):
        self.conn.rollback()
        with self.conn.transaction():
            self.conn.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(self.schema)))

    def load(self, docs=None, rels=None, replace=False, command="test"):
        return pg_load.load(self.conn, self.schema, docs or self.docs, rels or self.rels,
                            commit="c0", git_dirty=False, command=command, replace=replace)

    def query(self, text: str) -> list[tuple]:
        return self.conn.execute(sql.SQL(text).format(s=sql.Identifier(self.schema))).fetchall()

    def counts(self) -> tuple:
        return self.query("SELECT (SELECT count(*) FROM {s}.documents), (SELECT count(*) FROM {s}.relationships),"
                          " (SELECT count(*) FROM {s}.loads)")[0]

    def schema_exists(self) -> bool:
        return bool(self.conn.execute("SELECT 1 FROM pg_namespace WHERE nspname = %s", [self.schema]).fetchall())

    def execute(self, text: str) -> None:
        with self.conn.transaction():
            self.conn.execute(sql.SQL(text).format(s=sql.Identifier(self.schema)))

    def snapshot(self) -> list[list[tuple]]:
        return [self.query("SELECT * FROM {s}." + t + " ORDER BY 1, 2") for t in ("documents", "relationships")] + [
            self.query("SELECT * FROM {s}.loads ORDER BY 1")]

    def test_load_stores_rows_and_provenance(self):
        status, load_id = self.load()
        self.assertEqual(status, "loaded")
        self.assertEqual(self.counts(), (3, 3, 1))
        row = self.query("SELECT ext_id, type, text, meta FROM {s}.documents WHERE doc_id = 'attack:T0001'")[0]
        self.assertEqual(row, (ATTACK_EXT_ID, "technique", "tab\there \\ back",
                               {"name": "N", "platforms": ["Linux"], "detection_strategy": None}))
        self.assertEqual(self.query("SELECT text FROM {s}.documents WHERE doc_id = 'nvd:CVE-1000-0001'")[0][0],
                         "n\nline two")
        self.assertEqual(self.query("SELECT description FROM {s}.relationships ORDER BY source_id"),
                         [("(Citation: X)",), (None,), (None,)])
        loads = self.query("SELECT load_id, commit, git_dirty, command, documents_sha256, relationships_sha256,"
                           " documents_n, relationships_n FROM {s}.loads")
        self.assertEqual(loads, [(load_id, "c0", False, "test", pg_load.sha256_file(self.docs),
                                  pg_load.sha256_file(self.rels), 3, 3)])

    def test_load_creates_lookup_and_primary_key_indexes(self):
        self.load()
        rows = self.conn.execute("SELECT tablename, indexname, indexdef FROM pg_indexes WHERE schemaname = %s",
                                 [self.schema]).fetchall()
        names = {name for _, name, _ in rows}
        for name in ("documents_ext_id", "relationships_source", "relationships_target"):
            self.assertIn(name, names)
        columns = {name: d[d.rindex("(") + 1:d.rindex(")")] for _, name, d in rows}
        self.assertEqual([columns.get(n) for n in ("documents_ext_id", "relationships_source", "relationships_target")],
                         ["ext_id", "source_id, type", "target_id, type"])
        primary = [d for table, _, d in rows if table == "documents" and "UNIQUE" in d and "(doc_id)" in d]
        self.assertEqual(len(primary), 1)

    def test_count_mismatch_with_file_lines_rolls_back(self):
        real = pg_load.read_rows

        def drop_last(path, build):
            return real(path, build)[:-1]

        with mock.patch.object(pg_load, "read_rows", drop_last), \
                self.assertRaisesRegex(pg_load.LoadError, "documents: 2 rows in table, 3 lines in file"):
            self.load()
        self.assertFalse(self.schema_exists())

    def test_rerun_with_same_hashes_is_a_noop(self):
        _, load_id = self.load()
        self.assertEqual(self.load(), ("already loaded", load_id))
        self.assertEqual(self.counts(), (3, 3, 1))

    def test_different_hashes_refused_without_replace(self):
        self.load()
        rels = write_jsonl(self.dir / "rels2.jsonl", RELS[:2])
        with self.assertRaisesRegex(pg_load.LoadRefused, "--replace"):
            self.load(rels=rels)
        self.assertEqual(self.counts(), (3, 3, 1))

    def test_table_counts_disagreeing_with_latest_load_refused(self):
        self.load()
        with self.conn.transaction():
            self.query("DELETE FROM {s}.relationships WHERE type = 'uses' RETURNING 1")
        with self.assertRaisesRegex(pg_load.LoadRefused, "--replace"):
            self.load()

    def test_replace_adds_a_loads_row_and_leaves_only_new_rows(self):
        _, first = self.load()
        docs = write_jsonl(self.dir / "docs2.jsonl", DOCS[:2])
        rels = write_jsonl(self.dir / "rels2.jsonl", RELS[:1])
        status, second = self.load(docs=docs, rels=rels, replace=True)
        self.assertEqual(status, "loaded")
        self.assertGreater(second, first)
        self.assertEqual(self.counts(), (2, 1, 2))
        self.assertEqual(self.query("SELECT documents_n, relationships_n FROM {s}.loads ORDER BY load_id DESC")[0],
                         (2, 1))

    def test_replace_refused_while_another_table_references_documents(self):
        self.load()
        self.execute("CREATE TABLE {s}.embeddings_test (doc_id text PRIMARY KEY REFERENCES {s}.documents (doc_id))")
        self.execute("INSERT INTO {s}.embeddings_test VALUES ('kev:CVE-1000-0001')")
        self.execute("CREATE TABLE {s}.embeddings_test2 (doc_id text PRIMARY KEY REFERENCES {s}.documents (doc_id))")
        before = self.snapshot()
        changed = {"documents": {"docs": write_jsonl(self.dir / "docs2.jsonl", DOCS[:2])},
                   "relationships only": {"rels": write_jsonl(self.dir / "rels2.jsonl", RELS[:2])}}
        for case, files in changed.items():
            with self.subTest(case=case):
                with self.assertRaises(Exception) as cm:
                    self.load(replace=True, **files)
                self.assertIsInstance(cm.exception, pg_load.LoadRefused)
                message = str(cm.exception)
                for table in ("embeddings_test,", "embeddings_test2"):
                    self.assertIn(table, message)
                # Reloading recreates the foreign key, so only dropping unblocks the TRUNCATE.
                self.assertIn("drop those tables first", message)
                self.assertNotIn("reload those", message)
                self.assertIn("load them again after", message)
                self.assertEqual(self.snapshot(), before)
                self.assertEqual(self.query("SELECT doc_id FROM {s}.embeddings_test"), [("kev:CVE-1000-0001",)])

    def test_replace_ignores_foreign_keys_from_relationships_or_to_other_tables(self):
        self.load()
        self.execute("ALTER TABLE {s}.relationships ADD COLUMN doc_id text REFERENCES {s}.documents (doc_id)")
        self.execute("CREATE TABLE {s}.notes (load_id bigint REFERENCES {s}.loads (load_id))")
        status, _ = self.load(docs=write_jsonl(self.dir / "docs2.jsonl", DOCS[:2]), replace=True)
        self.assertEqual((status, self.counts()), ("loaded", (2, 3, 2)))

    def test_first_load_and_noop_unaffected_by_a_referencing_table(self):
        self.execute(pg_load.DDL)
        self.execute("CREATE TABLE {s}.embeddings_test (doc_id text PRIMARY KEY REFERENCES {s}.documents (doc_id))")
        status, load_id = self.load()
        self.assertEqual(status, "loaded")
        self.assertEqual(self.load(replace=True), ("already loaded", load_id))
        self.assertEqual(self.load(), ("already loaded", load_id))
        self.assertEqual(self.counts(), (3, 3, 1))

    def test_failure_mid_load_leaves_nothing_behind(self):
        bad = write_jsonl(self.dir / "bad.jsonl", [RELS[0], {**RELS[1], "target_id": None}, RELS[2]])
        with self.assertRaises(psycopg.errors.NotNullViolation):
            self.load(rels=bad)
        self.assertFalse(self.schema_exists())
        self.load()
        docs = write_jsonl(self.dir / "docs2.jsonl", DOCS[:1])
        with self.assertRaises(psycopg.errors.NotNullViolation):
            self.load(docs=docs, rels=bad, replace=True)
        self.assertEqual(self.counts(), (3, 3, 1))

    def test_password_absent_from_command_output_and_errors(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            load_postgres.run(["scripts/load_postgres.py"], self.url, self.schema, self.docs, self.rels)
        self.assertEqual(self.query("SELECT command FROM {s}.loads"), [("scripts/load_postgres.py",)])
        self.assertNotIn(self.password, out.getvalue())
        rels = write_jsonl(self.dir / "rels2.jsonl", RELS[:2])
        with self.assertRaises(pg_load.LoadRefused) as refused:
            load_postgres.run(["scripts/load_postgres.py"], self.url, self.schema, self.docs, rels)
        self.assertNotIn(self.password, str(refused.exception))
        wrong = self.password + "x"
        params = psycopg.conninfo.conninfo_to_dict(self.url)
        bad_url = psycopg.conninfo.make_conninfo(**{**params, "password": wrong})
        with self.assertRaises(psycopg.OperationalError) as failed:
            load_postgres.run(["scripts/load_postgres.py"], bad_url, self.schema, self.docs, self.rels)
        self.assertNotIn(self.password, str(failed.exception))


if __name__ == "__main__":
    unittest.main()
