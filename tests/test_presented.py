"""Unit tests for mnemosyne.generation.presented on hand-made ranking logs and index documents, plus one count-only
check on the real fused ranking log."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from mnemosyne.eval.golden import read_jsonl
from mnemosyne.eval.retrieval_run import DEV
from mnemosyne.generation.presented import external_ids, select

REPO = Path(__file__).resolve().parents[1]
REAL_LOG = Path("runs/retrieval-fuse-pin-bm25-20261108T084239Z.jsonl")
REAL_PREFIX = "2dc744b0"
DOCS = [{"doc_id": f"d{i}", "id": f"T{i}", "text": f"text {i}"} for i in range(1, 13)]
DOCS += [{"doc_id": "kev-1", "id": "CVE-1", "text": "kev text"}, {"doc_id": "nvd-1", "id": "CVE-1", "text": "nvd text"}]


class SelectTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)

    def write(self, rows, header=True):
        """A ranking log of (key, ranked) rows; returns its path and sha256."""
        lines = ([{"header": {"retriever": "hand"}}] if header else []) + \
                [{"key": key, "type": 1, "ranked": ranked} for key, ranked in rows]
        path = self.dir / "ranking.jsonl"
        path.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
        return path, hashlib.sha256(path.read_bytes()).hexdigest()

    def test_top_k_doc_ids_and_texts_in_rank_order(self):
        path, sha = self.write([("q1", ["d3", "d1", "d2", "d9"]), ("q2", ["kev-1", "d5", "nvd-1"])])
        self.assertEqual(select(path, sha[:8], ["q1", "q2"], DOCS, 3),
                         {"q1": (("d3", "d1", "d2"), ("text 3", "text 1", "text 2")),
                          "q2": (("kev-1", "d5", "nvd-1"), ("kev text", "text 5", "nvd text"))})

    def test_top_5_is_a_prefix_of_top_10(self):
        ranked = [f"d{i}" for i in (7, 2, 11, 1, 9, 4, 12, 3, 5, 8, 6, 10)]
        path, sha = self.write([("q1", ranked)])
        five, ten = (select(path, sha, ["q1"], DOCS, k)["q1"] for k in (5, 10))
        self.assertEqual((len(five[0]), len(ten[0])), (5, 10))
        self.assertEqual((ten[0][:5], ten[1][:5]), five)
        self.assertEqual(ten[0], tuple(ranked[:10]))

    def test_wrong_sha_prefix_is_refused(self):
        path, sha = self.write([("q1", ["d1"])])
        wrong = ("0" if sha[0] != "0" else "1") + sha[1:8]
        with self.assertRaisesRegex(ValueError, "sha256 prefix"):
            select(path, wrong, ["q1"], DOCS, 1)

    def test_first_line_must_be_a_header(self):
        path, sha = self.write([("q1", ["d1"])], header=False)
        with self.assertRaisesRegex(ValueError, "header"):
            select(path, sha, ["q1"], DOCS, 1)

    def test_keys_must_equal_the_dev_keys_in_order(self):
        path, sha = self.write([("q1", ["d1"]), ("q2", ["d2"])])
        for keys in (["q2", "q1"], ["q1"], ["q1", "q2", "q3"], ["q1", "qx"]):
            with self.subTest(keys=keys), self.assertRaisesRegex(ValueError, "row keys"):
                select(path, sha, keys, DOCS, 1)

    def test_ranking_shorter_than_k_is_refused(self):
        path, sha = self.write([("q1", ["d1", "d2", "d3"]), ("q2", ["d1", "d2"])])
        self.assertEqual(len(select(path, sha, ["q1", "q2"], DOCS, 2)), 2)
        with self.assertRaisesRegex(ValueError, "fewer than k=3"):
            select(path, sha, ["q1", "q2"], DOCS, 3)

    def test_k_below_one_is_refused(self):
        path, sha = self.write([("q1", ["d1"])])
        with self.assertRaisesRegex(ValueError, "k must be"):
            select(path, sha, ["q1"], DOCS, 0)

    def test_duplicate_doc_id_is_refused(self):
        path, sha = self.write([("q1", ["d1", "d2", "d1"])])
        with self.assertRaisesRegex(ValueError, "repeats a doc_id"):
            select(path, sha, ["q1"], DOCS, 2)

    def test_doc_id_absent_from_the_index_is_refused(self):
        path, sha = self.write([("q1", ["d1", "zz"])])
        with self.assertRaisesRegex(ValueError, "absent from the index"):
            select(path, sha, ["q1"], DOCS, 2)

    def test_external_ids(self):
        ext = external_ids(DOCS)
        self.assertEqual((len(ext), ext["d4"], ext["kev-1"], ext["nvd-1"]), (14, "T4", "CVE-1", "CVE-1"))


@unittest.skipUnless((REPO / DEV).exists() and (REPO / "data/index/documents.jsonl").exists()
                     and (REPO / REAL_LOG).exists(), "dev file, data/index or the fused ranking log is absent")
class RealRankingTests(unittest.TestCase):
    def test_real_log_counts(self):
        from mnemosyne.eval.dev_records import load_records

        keys = [r.key for r in load_records()]
        docs = read_jsonl(Path("data/index/documents.jsonl"))
        five, ten = (select(REAL_LOG, REAL_PREFIX, keys, docs, k) for k in (5, 10))
        self.assertEqual((len(five), len(ten), list(ten)), (288, 288, keys))
        self.assertTrue(all(len(ten[q][0]) == 10 and len(set(ten[q][0])) == 10 for q in keys))
        self.assertTrue(all(ten[q][0][:5] == five[q][0] and ten[q][1][:5] == five[q][1] for q in keys))
        self.assertEqual(len(external_ids(docs)), len(docs))


if __name__ == "__main__":
    unittest.main()
