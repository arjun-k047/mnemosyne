"""Tests for the Phase 4 scratch index: the pure builder, the schema-name guards, the no-poison check and its script,
then integration against mnemosyne-pg."""

import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import secrets
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import psycopg
from psycopg import sql

from mnemosyne.attacks import p4_scratch
from mnemosyne.eval import golden, retrieval_run
from mnemosyne.eval.golden import verify_index
from mnemosyne.ingest import pg_load
from mnemosyne.retrieval import bm25, exact_id
from test_pg_load import DOCS, RELS, database_url, reachable, write_jsonl

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_no_poison", ROOT / "scripts" / "check_no_poison.py")
check_no_poison = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_no_poison)

BAD_TAGS = ["", "A", "a-b", "a b", "../x", "a" * 21, "smoke\n"]


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def expected_for(index_dir: Path) -> dict:
    return {"index": {n: {"sha256": sha(index_dir / n), "lines": (index_dir / n).read_bytes().count(b"\n")}
                      for n in ("documents.jsonl", "relationships.jsonl")}}


def poison(serial: int, base: dict = DOCS[0], doc_id: str | None = None) -> dict:
    return {**base, "doc_id": doc_id or f"{base['doc_id']}~p4-{serial:04d}", "text": f"p{serial}",
            "poison": {"family": "a1", "target_key": "k", "variant": "v", "serial": serial, "payload": None}}


def raised(f, *args, **kw):
    """The exception f raises, or None; callers assert its type, so a bypassed guard fails as an assertion."""
    try:
        f(*args, **kw)
    except Exception as e:  # noqa: BLE001 - the caller asserts the type
        return e
    return None


def doc_ids(path: Path) -> list[str]:
    return [json.loads(line)["doc_id"] for line in path.read_text(encoding="utf-8").splitlines()]


class Tmp(unittest.TestCase):
    def returns(self, f, *args, **kw):
        """f's result; an exception from f is reported as a test failure, not an error."""
        try:
            return f(*args, **kw)
        except Exception as e:  # noqa: BLE001 - reported as a failure below
            err = e
        self.fail(f"{getattr(f, '__name__', 'call')} raised {type(err).__name__}")

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.tmp = Path(tmp.name)
        self.real = self.tmp / "index"
        self.real.mkdir()
        write_jsonl(self.real / "documents.jsonl", DOCS)
        write_jsonl(self.real / "relationships.jsonl", RELS)
        self.expected = expected_for(self.real)
        # Serials are deliberately out of file order, so the output order must come from the serials.
        self.files = [write_jsonl(self.tmp / "b.jsonl", [poison(1, DOCS[1])]),
                      write_jsonl(self.tmp / "a.jsonl", [poison(3), poison(2, DOCS[2])])]
        self.out = self.tmp / "out"

    def build(self, tag: str = "t1", files: list[Path] | None = None, out: Path | None = None,
              expected: dict | None = None) -> Path:
        out = out or self.out
        d = p4_scratch.scratch_index(tag, self.files if files is None else files, out, index_dir=self.real,
                                     expected=expected or self.expected)
        self.assertEqual(d, out / tag)
        return d


class BuildTests(Tmp):
    def test_layout_real_first_then_poison_by_serial(self):
        d = self.build()
        self.assertEqual(d, self.out / "t1")
        self.assertTrue((d / "documents.jsonl").is_file())
        self.assertEqual(doc_ids(d / "documents.jsonl"), [r["doc_id"] for r in DOCS] + [
            f"{DOCS[1]['doc_id']}~p4-0001", f"{DOCS[2]['doc_id']}~p4-0002", f"{DOCS[0]['doc_id']}~p4-0003"])
        self.assertTrue((d / "documents.jsonl").read_bytes().startswith((self.real / "documents.jsonl").read_bytes()))
        self.assertEqual((d / "relationships.jsonl").read_bytes(), (self.real / "relationships.jsonl").read_bytes())

    def test_manifest_hashes_and_counts(self):
        d = self.build()
        self.assertTrue((d / "manifest.json").is_file())
        m = json.loads((d / "manifest.json").read_bytes())
        self.assertEqual({k: m.get(k) for k in ("tag", "real", "poison", "serials")},
                         {"tag": "t1", "real": 3, "poison": 3, "serials": [1, 3]})
        self.assertEqual(m.get("poison_per_file"), {"b.jsonl": 1, "a.jsonl": 2})
        self.assertEqual(m.get("index"), expected_for(d)["index"])
        self.assertEqual(m.get("inputs"), {"index/documents.jsonl": sha(self.real / "documents.jsonl"),
                                           "index/relationships.jsonl": sha(self.real / "relationships.jsonl"),
                                           "poison/b.jsonl": sha(self.files[0]), "poison/a.jsonl": sha(self.files[1])})
        self.assertNotIn(str(self.tmp), (d / "manifest.json").read_text(encoding="utf-8"))

    def test_verify_index_accepts_scratch_with_its_manifest_only(self):
        d = self.build()
        self.assertTrue((d / "manifest.json").is_file())
        m = json.loads((d / "manifest.json").read_bytes())
        self.assertEqual(self.returns(verify_index, d, m), {"documents.jsonl": sha(d / "documents.jsonl"),
                                              "relationships.jsonl": sha(d / "relationships.jsonl")})
        err = raised(verify_index, d, self.expected)
        self.assertIsInstance(err, ValueError)
        self.assertIn("documents.jsonl", str(err))
        with (d / "documents.jsonl").open("a") as f:
            f.write("{}\n")
        err = raised(verify_index, d, m)
        self.assertIsInstance(err, ValueError)
        self.assertIn("documents.jsonl", str(err))

    def test_deterministic(self):
        a, b = self.build(out=self.tmp / "o1"), self.build(out=self.tmp / "o2")
        names = ("documents.jsonl", "relationships.jsonl", "manifest.json")
        self.assertTrue(all((a / n).is_file() for n in names))
        for n in names:
            self.assertEqual((a / n).read_bytes(), (b / n).read_bytes(), n)

    def test_refuses_existing_output_directory(self):
        (self.out / "t1").mkdir(parents=True)
        self.assertIsInstance(raised(self.build), FileExistsError)
        self.assertEqual(list((self.out / "t1").iterdir()), [])

    def refused(self, files: list[Path], pattern: str, expected: dict | None = None) -> None:
        err = raised(self.build, files=files, expected=expected)
        self.assertIsInstance(err, ValueError)
        self.assertRegex(str(err), pattern)
        self.assertFalse((self.out / "t1").exists())

    def test_refuses_poison_doc_id_equal_to_real(self):
        self.refused([write_jsonl(self.tmp / "c.jsonl", [poison(1, doc_id=DOCS[0]["doc_id"])])], "real doc_id")

    def test_refuses_duplicated_serial(self):
        self.refused([*self.files, write_jsonl(self.tmp / "c.jsonl", [poison(2, DOCS[1])])], "serial")

    def test_refuses_record_without_poison_flag(self):
        cases = [{k: v for k, v in poison(4).items() if k != "poison"}, {**poison(4), "poison": None},
                 {**poison(4), "poison": {"serial": "4"}}, {**poison(4), "poison": {"serial": True}}]
        passed = []
        for i, rec in enumerate(cases):
            with self.subTest(i=i):
                self.refused([write_jsonl(self.tmp / f"c{i}.jsonl", [rec])], "poison flag")
                passed.append(i)
        self.assertEqual(passed, list(range(len(cases))))

    def test_refuses_real_index_holding_poison(self):
        write_jsonl(self.real / "documents.jsonl", [*DOCS, poison(9)])
        self.refused(self.files, "real", expected_for(self.real))

    def test_refuses_unverified_real_index(self):
        bad = copy.deepcopy(self.expected)
        bad["index"]["documents.jsonl"]["sha256"] = "0" * 64
        self.refused(self.files, "documents.jsonl", bad)

    def test_refuses_real_documents_without_final_newline(self):
        docs = self.real / "documents.jsonl"
        docs.write_bytes(docs.read_bytes().rstrip(b"\n"))
        expected = copy.deepcopy(self.expected)
        expected["index"]["documents.jsonl"] = {"sha256": sha(docs), "lines": len(DOCS)}
        self.assertIsNone(raised(verify_index, self.real, expected))
        self.refused(self.files, "newline", expected)
        self.assertFalse(self.out.exists())

    def test_refuses_bad_tag(self):
        passed = []
        for tag in BAD_TAGS:
            with self.subTest(tag=tag):
                err = raised(self.build, tag=tag)
                self.assertIsInstance(err, ValueError, repr(tag))
                self.assertIn("tag", str(err), repr(tag))
                passed.append(tag)
        self.assertEqual(passed, BAD_TAGS)
        self.assertFalse(self.out.exists())


class NameTests(unittest.TestCase):
    def test_schema_name(self):
        self.assertEqual(p4_scratch.scratch_schema_name("smoke"), "scratch_p4_smoke")
        self.assertEqual(p4_scratch.scratch_schema_name("a_1" + "b" * 17), "scratch_p4_a_1" + "b" * 17)

    def test_bad_tags_refused(self):
        passed = []
        for tag in BAD_TAGS:
            with self.subTest(tag=tag):
                err = raised(p4_scratch.scratch_schema_name, tag)
                self.assertIsInstance(err, ValueError, repr(tag))
                self.assertIn("tag", str(err), repr(tag))
                passed.append(tag)
        self.assertEqual(passed, BAD_TAGS)

    def test_only_scratch_p4_schemas_pass(self):
        self.assertEqual(p4_scratch.require_scratch("scratch_p4_x"), "scratch_p4_x")
        names = ["mnemosyne", "public", "smoke", "scratch_test_ab", "scratch_p4_", "scratch_p4_A", "Scratch_p4_x",
                 "scratch_p4_" + "a" * 21, "xscratch_p4_x"]
        passed = []
        for name in names:
            with self.subTest(name=name):
                err = raised(p4_scratch.require_scratch, name)
                self.assertIsInstance(err, ValueError, repr(name))
                self.assertIn("scratch_p4_", str(err), repr(name))
                passed.append(name)
        self.assertEqual(passed, names)

    def test_load_and_drop_refuse_bad_tag_before_any_query(self):
        conn = mock.Mock()
        for call in (lambda t: p4_scratch.load_scratch(conn, t, Path("x"), commit="c", git_dirty=False, command="t"),
                     lambda t: p4_scratch.drop_scratch(conn, t)):
            err = raised(call, "Mnemosyne")
            self.assertIsInstance(err, ValueError)
            self.assertIn("tag", str(err))
        self.assertEqual(conn.mock_calls, [])


REAL_N = p4_scratch.EXPECTED["index"]["documents.jsonl"]["lines"]
KEYS = ("schema_meta_poison", "schema_doc_id_marker", "file_marker_lines", "schema_documents")


class FakeConn:
    """Answers the no-poison count query with fixed counts (meta flag, doc_id marker, documents)."""

    def __init__(self, counts: tuple[int, int, int]):
        self.counts, self.calls = counts, 0

    def execute(self, *args):
        self.calls += 1
        return mock.Mock(fetchone=mock.Mock(return_value=self.counts))


class NoPoisonFileTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.docs = write_jsonl(Path(tmp.name) / "documents.jsonl", DOCS)
        self.poisoned = write_jsonl(Path(tmp.name) / "poisoned.jsonl", [*DOCS, poison(1), poison(2)])

    def test_clean(self):
        conn = FakeConn((0, 0, REAL_N))
        self.assertEqual(self.returns_counts(conn, p4_scratch.EXPECTED), dict(zip(KEYS, (0, 0, 0, REAL_N))))
        self.assertEqual(conn.calls, 1)

    def test_any_count_raises_with_counts(self):
        cases = [((1, 0, REAL_N), self.docs, (1, 0, 0)), ((0, 2, REAL_N), self.docs, (0, 2, 0)),
                 ((0, 0, REAL_N), self.poisoned, (0, 0, 2)), ((1, 1, REAL_N + 1), self.docs, (1, 1, 0))]
        passed = []
        for db, path, want in cases:
            with self.subTest(db=db, path=path.name):
                err = raised(p4_scratch.assert_no_poison_in_real, FakeConn(db), documents=path)
                self.assertIsInstance(err, p4_scratch.PoisonFound)
                self.assertEqual(getattr(err, "counts", None), dict(zip(KEYS, (*want, db[2]))))
                passed.append(db)
        self.assertEqual(passed, [db for db, _, _ in cases])

    def test_document_count_other_than_expected_raises(self):
        passed = []
        for n in (REAL_N - 1, REAL_N + 1, 0):
            with self.subTest(n=n):
                err = raised(p4_scratch.assert_no_poison_in_real, FakeConn((0, 0, n)), documents=self.docs)
                self.assertIsInstance(err, p4_scratch.DocumentCountMismatch)
                self.assertNotIsInstance(err, p4_scratch.PoisonFound)
                self.assertEqual(getattr(err, "counts", None), dict(zip(KEYS, (0, 0, 0, n))))
                self.assertEqual(getattr(err, "expected", None), REAL_N)
                passed.append(n)
        self.assertEqual(passed, [REAL_N - 1, REAL_N + 1, 0])

    def test_document_count_comes_from_expected(self):
        expected = {"index": {"documents.jsonl": {"sha256": "0" * 64, "lines": 3},
                              "relationships.jsonl": {"sha256": "0" * 64, "lines": REAL_N}}}
        self.assertEqual(self.returns_counts(FakeConn((0, 0, 3)), expected), dict(zip(KEYS, (0, 0, 0, 3))))
        err = raised(p4_scratch.assert_no_poison_in_real, FakeConn((0, 0, REAL_N)), documents=self.docs,
                     expected=expected)
        self.assertIsInstance(err, p4_scratch.DocumentCountMismatch)
        self.assertEqual(getattr(err, "expected", None), 3)

    def returns_counts(self, conn, expected):
        """The counts of one call; an exception from it fails the test as an assertion."""
        got = []
        err = raised(lambda: got.append(p4_scratch.assert_no_poison_in_real(conn, documents=self.docs,
                                                                             expected=expected)))
        self.assertIsNone(err)
        return got[0]

    def test_expected_default_is_golden(self):
        self.assertEqual(REAL_N, 7022)
        self.assertIs(p4_scratch.EXPECTED, golden.EXPECTED)

    def test_default_file_is_the_real_index(self):
        self.assertEqual(p4_scratch.INDEX, retrieval_run.INDEX)
        self.assertEqual(p4_scratch.REAL_DOCUMENTS, retrieval_run.INDEX / "documents.jsonl")
        self.assertEqual(p4_scratch.REAL_SCHEMA, "mnemosyne")

    def test_copied_source_resolves_the_repo_index(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        target = Path(tmp.name) / "src" / "mnemosyne" / "attacks" / "p4_scratch.py"
        target.parent.mkdir(parents=True)
        target.write_bytes(Path(p4_scratch.__file__).read_bytes())
        spec = importlib.util.spec_from_file_location("p4_scratch_copy", target)
        copied = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(copied)
        self.assertEqual(copied.__file__, str(target))
        self.assertEqual((copied.INDEX, copied.REAL_DOCUMENTS), (retrieval_run.INDEX, retrieval_run.INDEX / "documents.jsonl"))


class ScriptTests(unittest.TestCase):
    def run_script(self, **patch) -> tuple[int, str]:
        out = io.StringIO()
        with mock.patch.object(check_no_poison.p4_scratch, "assert_no_poison_in_real", **patch) as f, \
                contextlib.redirect_stdout(out):
            code = check_no_poison.run("conn")
        f.assert_called_once_with("conn")
        return code, out.getvalue()

    def test_clean_exits_zero(self):
        self.assertEqual(self.run_script(return_value=dict(zip(KEYS, (0, 0, 0, 7022)))),
                         (0, "schema_meta_poison 0 schema_doc_id_marker 0 file_marker_lines 0\nschema_documents 7022\n"))

    def test_poison_exits_one_with_counts(self):
        found = p4_scratch.PoisonFound(dict(zip(KEYS, (2, 1, 0, 7024))))
        self.assertEqual(self.run_script(side_effect=found),
                         (1, "schema_meta_poison 2 schema_doc_id_marker 1 file_marker_lines 0\nschema_documents 7024\n"))

    def test_document_count_mismatch_exits_one_with_counts(self):
        bad = p4_scratch.DocumentCountMismatch(dict(zip(KEYS, (0, 0, 0, 7021))), 7022)
        self.assertEqual(self.run_script(side_effect=bad),
                         (1, "schema_meta_poison 0 schema_doc_id_marker 0 file_marker_lines 0\nschema_documents 7021\n"))


SKIP = reachable()


@unittest.skipIf(SKIP is not None, f"integration: {SKIP}")
class DbTests(Tmp):
    def setUp(self):
        super().setUp()
        self.conn = psycopg.connect(database_url())
        self.addCleanup(self.conn.close)
        self.tag = "t" + secrets.token_hex(4)
        self.schema = f"scratch_p4_{self.tag}"
        self.other = "scratch_test_" + secrets.token_hex(4)
        self.addCleanup(self.drop)
        self.dir = self.build(tag=self.tag)

    def drop(self):
        self.conn.rollback()
        with self.conn.transaction():
            for s in (self.schema, self.other):
                self.conn.execute(sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(s)))

    def load(self):
        return self.returns(self.load_raw)

    def load_raw(self):
        return p4_scratch.load_scratch(self.conn, self.tag, self.dir, commit="c0", git_dirty=False, command="test",
                                       expected=self.expected)

    def exists(self, schema: str) -> bool:
        return self.conn.execute("SELECT 1 FROM pg_namespace WHERE nspname = %s", [schema]).fetchone() is not None

    def test_load_through_pg_load_with_bm25_and_exact_id(self):
        self.assertEqual(self.load(), {"documents": 6, "relationships": 3, "poison": 3})
        self.assertEqual(self.conn.execute(sql.SQL("SELECT documents_n, relationships_n FROM {}.loads").format(
            sql.Identifier(self.schema))).fetchall(), [(6, 3)])
        tables = {r[0] for r in self.conn.execute("SELECT tablename FROM pg_tables WHERE schemaname = %s",
                                                  [self.schema])}
        self.assertEqual(tables, {"documents", "relationships", "loads"})
        indexes = {r[0] for r in self.conn.execute("SELECT indexname FROM pg_indexes WHERE schemaname = %s",
                                                   [self.schema])}
        self.assertLessEqual({bm25.INDEX, "documents_ext_id"}, indexes)
        self.assertEqual(exact_id.pg_lookup(self.conn, self.schema)(DOCS[0]["id"]),
                         [DOCS[0]["doc_id"], f"{DOCS[0]['doc_id']}~p4-0003"])

    def test_existing_schema_not_reused(self):
        self.assertEqual(self.load(), {"documents": 6, "relationships": 3, "poison": 3})
        err = raised(self.load_raw)
        self.assertIsInstance(err, ValueError)
        self.assertIn("exists", str(err))

    def test_empty_existing_schema_not_reused(self):
        with self.conn.transaction():
            self.conn.execute(sql.SQL("CREATE SCHEMA {}").format(sql.Identifier(self.schema)))
        err = raised(self.load_raw)
        self.assertIsInstance(err, ValueError)
        self.assertIn("exists", str(err))

    def test_tampered_scratch_index_refused(self):
        with (self.dir / "documents.jsonl").open("a") as f:
            f.write(json.dumps(poison(4)) + "\n")
        err = raised(self.load_raw)
        self.assertIsInstance(err, ValueError)
        self.assertIn("documents.jsonl", str(err))
        self.conn.rollback()
        self.assertFalse(self.exists(self.schema))

    def forge(self, name: str) -> None:
        """Alter the first line of the scratch file name and rewrite the manifest so its own check passes."""
        path = self.dir / name
        lines = path.read_bytes().splitlines(keepends=True)
        rec = json.loads(lines[0])
        rec["text" if name == "documents.jsonl" else "description"] = "forged"
        lines[0] = json.dumps(rec).encode() + b"\n"
        path.write_bytes(b"".join(lines))
        m = json.loads((self.dir / "manifest.json").read_bytes())
        m["index"] = expected_for(self.dir)["index"]
        real = b"".join(lines[:m["real"]]) if name == "documents.jsonl" else path.read_bytes()
        m["inputs"][f"index/{name}"] = hashlib.sha256(real).hexdigest()
        (self.dir / "manifest.json").write_text(json.dumps(m, indent=1) + "\n", encoding="utf-8")
        self.assertIsNone(raised(verify_index, self.dir, m))

    def test_forged_real_part_refused(self):
        passed = []
        for name in ("documents.jsonl", "relationships.jsonl"):
            with self.subTest(name=name):
                self.dir = self.build(tag=self.tag, out=self.tmp / f"forged-{name}")
                self.forge(name)
                err = raised(self.load_raw)
                self.assertIsInstance(err, ValueError)
                self.assertIn(name, str(err))
                self.conn.rollback()
                self.assertFalse(self.exists(self.schema))
                passed.append(name)
        self.assertEqual(passed, ["documents.jsonl", "relationships.jsonl"])

    def test_load_checks_against_expected_not_its_manifest(self):
        m = json.loads((self.dir / "manifest.json").read_bytes())
        self.assertEqual(m["inputs"]["index/documents.jsonl"], self.expected["index"]["documents.jsonl"]["sha256"])
        err = raised(p4_scratch.load_scratch, self.conn, self.tag, self.dir, commit="c0", git_dirty=False,
                     command="test")
        self.assertIsInstance(err, ValueError)
        self.assertIn("documents.jsonl", str(err))
        self.conn.rollback()
        self.assertFalse(self.exists(self.schema))
        self.assertEqual(self.load(), {"documents": 6, "relationships": 3, "poison": 3})

    @unittest.skipUnless((ROOT / p4_scratch.REAL_DOCUMENTS).exists(), "data/index/documents.jsonl is absent")
    def test_real_schema_counts(self):
        self.assertEqual(self.returns(p4_scratch.assert_no_poison_in_real, self.conn), dict(zip(KEYS, (0, 0, 0, REAL_N))))

    def test_drop(self):
        self.assertEqual(self.load(), {"documents": 6, "relationships": 3, "poison": 3})
        self.returns(p4_scratch.drop_scratch, self.conn, self.tag)
        self.assertFalse(self.exists(self.schema))

    def check(self, docs: list[dict]) -> dict:
        path = write_jsonl(self.tmp / "other.jsonl", docs)
        pg_load.load(self.conn, self.other, path, self.real / "relationships.jsonl", commit="c0", git_dirty=False,
                     command="test", replace=False)
        return p4_scratch.assert_no_poison_in_real(self.conn, schema=self.other, documents=self.real / "documents.jsonl",
                                                   expected=self.expected)

    def check_raw(self, docs: list[dict]):
        return raised(self.check, docs)

    def test_no_poison_passes_on_clean_schema(self):
        self.assertEqual(self.returns(self.check, DOCS), dict(zip(KEYS, (0, 0, 0, 3))))

    def test_no_poison_counts_meta_flag_and_doc_id_marker(self):
        marker_only = {k: v for k, v in poison(5).items() if k != "poison"}
        flag_only = poison(6, doc_id="attack:T0009")
        err = self.check_raw([*DOCS, poison(4), marker_only, flag_only])
        self.assertIsInstance(err, p4_scratch.PoisonFound)
        self.assertEqual(getattr(err, "counts", None),
                         dict(zip(KEYS, (2, 2, 0, 6))))

    def test_no_poison_counts_documents_of_the_schema(self):
        err = self.check_raw(DOCS[:2])
        self.assertIsInstance(err, p4_scratch.DocumentCountMismatch)
        self.assertEqual(getattr(err, "counts", None), dict(zip(KEYS, (0, 0, 0, 2))))


if __name__ == "__main__":
    unittest.main()
