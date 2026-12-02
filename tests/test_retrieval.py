"""Unit tests for mnemosyne.eval.retrieval_metrics and the dev-only harness in mnemosyne.eval.retrieval_run."""

import hashlib
import json
import math
import subprocess
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

from mnemosyne.eval import golden
from mnemosyne.eval.retrieval_metrics import KS, band, row_metrics, type6_margins
from mnemosyne.eval.retrieval_run import DEV, TYPE6, header, load, read_dev, run, summarise, write_run

REPO = Path(__file__).resolve().parents[1]
BELOW = lambda x: math.nextafter(x, -math.inf)  # noqa: E731


def zeros() -> dict[str, float]:
    return {**{f"hit@{k}": 0.0 for k in KS}, **{f"recall@{k}": 0.0 for k in KS}, "mrr@10": 0.0}


def at(rank: int, n: int = 60) -> list[str]:
    """A ranked list of n filler ids with the gold id "g" at a 1-based rank."""
    ranked = [f"x{i}" for i in range(n - 1)]
    ranked.insert(rank - 1, "g")
    return ranked


def mean(summary: dict, group: str, level: str, metric: str):
    return summary.get(group, {}).get(level, {}).get(metric, {}).get("value")


class RowMetricsTests(unittest.TestCase):
    def test_hit_and_recall_with_partial_gold(self):
        m = row_metrics(["a", "x", "b", "y"], ["a", "b", "c"])
        self.assertEqual((m["hit@1"], m["recall@1"], m["recall@5"], m["recall@50"]), (1.0, 1 / 3, 2 / 3, 2 / 3))

    def test_reciprocal_rank_at_one_three_and_eleven(self):
        self.assertEqual([row_metrics(at(r), ["g"])["mrr@10"] for r in (1, 3, 10, 11)], [1.0, 1 / 3, 0.1, 0.0])

    def test_rank_eleven_is_still_a_hit_at_fifty(self):
        m = row_metrics(at(11), ["g"])
        self.assertEqual((m["hit@10"], m["hit@50"], m["recall@50"]), (0.0, 1.0, 1.0))

    def test_k_cut_at_k(self):
        for rank, k in ((1, 1), (5, 5), (10, 10), (50, 50)):
            with self.subTest(k=k):
                self.assertEqual(row_metrics(at(rank), ["g"])[f"hit@{k}"], 1.0)
                self.assertEqual(row_metrics(at(rank + 1), ["g"])[f"hit@{k}"], 0.0)

    def test_gold_absent_scores_zero(self):
        self.assertEqual(row_metrics(["x", "y"], ["g"]), zeros())

    def test_empty_ranked_list_scores_zero(self):
        self.assertEqual(row_metrics([], ["g"]), zeros())

    def test_duplicate_doc_id_raises(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            row_metrics(["a", "b", "a"], ["g"])

    def test_duplicate_raises_on_a_row_with_no_gold_too(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            row_metrics(["a", "a"], [])

    def test_row_with_no_gold_is_not_measurable(self):
        self.assertIsNone(row_metrics(["a"], []))


class IdLevelTests(unittest.TestCase):
    EXT = {"kev:CVE-1": "CVE-1", "nvd:CVE-1": "CVE-1", "kev:CVE-2": "CVE-2"}

    def test_sibling_counts_at_id_level_only(self):
        self.assertEqual(row_metrics(["nvd:CVE-1"], ["kev:CVE-1"])["hit@1"], 0.0)
        self.assertEqual(row_metrics(["nvd:CVE-1"], ["kev:CVE-1"], self.EXT)["hit@1"], 1.0)

    def test_id_level_recall_counts_each_external_id_once(self):
        gold = ["kev:CVE-1", "nvd:CVE-1", "kev:CVE-2"]
        self.assertEqual(row_metrics(["nvd:CVE-1"], gold)["recall@1"], 1 / 3)
        self.assertEqual(row_metrics(["nvd:CVE-1"], gold, self.EXT)["recall@1"], 1 / 2)


class BandTests(unittest.TestCase):
    def test_edges_are_lower_inclusive(self):
        cases = {0.01: "[0.01, 0.05)", BELOW(0.05): "[0.01, 0.05)", 0.05: "[0.05, 0.1)",
                 BELOW(0.10): "[0.05, 0.1)", 0.10: "[0.1, inf)", 0.9: "[0.1, inf)"}
        self.assertEqual({m: band(m) for m in cases}, cases)

    def test_below_the_gate_margin_raises(self):
        with self.assertRaisesRegex(ValueError, "below"):
            band(BELOW(0.01))


class Type6MarginTests(unittest.TestCase):
    def test_margin_is_gold_score_minus_best_other(self):
        texts = {"A": "alpha beta", "B": "alpha gamma", "C": "delta"}
        vectors, vectorize = golden.tfidf(texts)
        q = vectorize("alpha beta beta")
        want = golden.cosine(q, vectors["A"]) - golden.cosine(q, vectors["B"])
        self.assertAlmostEqual(type6_margins({"A": "alpha beta beta"}, texts).get("A", math.nan), want)


def row(key, gold, group="2", type_=2):
    return {"key": key, "type": type_, "group": group, "query": f"query {key}", "gold": gold}


class HarnessTests(unittest.TestCase):
    EXT = {"d1": "E1", "d2": "E2", "d3": "E3"}

    def test_retriever_receives_only_the_query_string(self):
        calls = []

        def spy(*args, **kwargs):
            calls.append((args, kwargs))
            return ["d1"]

        rows = [row("r1", ["d1"]), row("r2", [], "7-no-gold", 7)]
        run(spy, rows, self.EXT)
        self.assertEqual(calls, [(("query r1",), {}), (("query r2",), {})])

    def test_gold_less_rows_are_counted_not_averaged(self):
        rows = [row("r1", ["d1"]), row("r2", ["d2"]), row("r3", [])]
        s = summarise(run(lambda q: ["d1"], rows, self.EXT))
        self.assertEqual((s.get("2", {}).get("rows"), s.get("2", {}).get("not_measurable")), (3, 1))
        self.assertEqual(mean(s, "2", "document", "hit@1"), 0.5)
        self.assertEqual(mean(s, "2", "id", "hit@1"), 0.5)

    def test_group_with_no_measurable_row_has_counts_only(self):
        s = summarise(run(lambda q: [], [row("r1", [], "7-no-gold", 7)], self.EXT))
        self.assertEqual(s.get("7-no-gold"), {"rows": 1, "not_measurable": 1, "returned_nothing": 1})

    def test_returned_nothing_counts_empty_lists(self):
        out = {"query r1": [], "query r2": ["d3"], "query r3": []}
        rows = [row("r1", ["d1"]), row("r2", ["d2"]), row("r3", [])]
        s = summarise(run(out.__getitem__, rows, self.EXT))
        self.assertEqual(s.get("2", {}).get("returned_nothing"), 2)

    def test_type6_rows_are_also_grouped_by_band_and_stratum(self):
        r = row("t", ["d1"], "6", 6) | {"band": "[0.01, 0.05)", "stratum": "technique|short"}
        s = summarise(run(lambda q: ["d1"], [r], self.EXT))
        groups = ("6", "6 band [0.01, 0.05)", "6 stratum technique|short")
        self.assertEqual([mean(s, g, "id", "mrr@10") for g in groups], [1.0, 1.0, 1.0])
        self.assertIsNone(s.get("6 stratum technique|short", {}).get("id", {}).get("mrr@10", {}).get("ci95", 0))

    RANKED_EXT = {"g": "G"} | {f"x{i}": f"X{i}" for i in range(9)}

    @staticmethod
    def ranked_at(q: str) -> list[str]:
        """d1 at a rank set by the row number, so reciprocal ranks vary across rows."""
        return at(int(q.split()[-1][1:]) % 7 + 1, 10)

    def test_group_interval_does_not_depend_on_other_groups(self):
        a = [row(f"a{i}", ["g"], "3", 3) for i in range(15)]
        b = [row(f"b{i}", ["g"], "4", 4) for i in range(20)]
        alone = summarise(run(self.ranked_at, b, self.RANKED_EXT))["4"]["document"]["mrr@10"]["ci95"]
        together = summarise(run(self.ranked_at, a + b, self.RANKED_EXT))["4"]["document"]["mrr@10"]["ci95"]
        self.assertEqual(alone, together)

    def test_groups_of_equal_size_and_values_get_equal_intervals(self):
        rows = [row(f"{g}{i}", ["g"], t, int(t)) for g, t in (("a", "3"), ("b", "4")) for i in range(20)]
        s = summarise(run(self.ranked_at, rows, self.RANKED_EXT))
        self.assertIsNotNone(s["3"]["document"]["mrr@10"]["ci95"])
        self.assertEqual(s["3"]["document"]["mrr@10"]["ci95"], s["4"]["document"]["mrr@10"]["ci95"])

    def test_run_scores_a_sibling_at_id_level_only(self):
        ext = {"kev:CVE-1": "CVE-1", "nvd:CVE-1": "CVE-1"}
        s = summarise(run(lambda q: ["nvd:CVE-1"], [row("r1", ["kev:CVE-1"], "3", 3)], ext))
        self.assertEqual((mean(s, "3", "document", "hit@1"), mean(s, "3", "id", "hit@1")), (0.0, 1.0))

    def test_write_run_refuses_either_existing_file(self):
        results = run(lambda q: ["d1"], [row("r1", ["d1"])], self.EXT)
        head = {"retriever": "spy", "utc": "20260101T000000Z"}
        for suffix in (".jsonl", ".json"):
            with self.subTest(existing=suffix), tempfile.TemporaryDirectory() as tmp:
                existing = Path(tmp) / f"retrieval-spy-20260101T000000Z{suffix}"
                existing.write_text("keep\n")
                with self.assertRaises(FileExistsError):
                    write_run(head, results, summarise(results), Path(tmp))
                self.assertEqual(existing.read_text(), "keep\n")

    def test_duplicate_from_retriever_raises(self):
        with self.assertRaisesRegex(ValueError, "duplicate"):
            run(lambda q: ["d1", "d1"], [row("r1", [])], self.EXT)

    def test_write_run_logs_header_and_top_100_and_never_overwrites(self):
        results = run(lambda q: [f"d{i}" for i in range(150)], [row("r1", ["d1"])], self.EXT | {f"d{i}": "E"
                                                                                                for i in range(150)})
        head = {"retriever": "spy", "utc": "20260101T000000Z", "tie_rule": "t"}
        with tempfile.TemporaryDirectory() as tmp:
            log, summary_path = write_run(head, results, summarise(results), Path(tmp))
            lines = [json.loads(x) for x in log.read_text().splitlines()] if log.is_file() else []
            self.assertEqual((log.name, summary_path.name), ("retrieval-spy-20260101T000000Z.jsonl",
                                                              "retrieval-spy-20260101T000000Z.json"))
            top = [f"d{i}" for i in range(100)]
            self.assertEqual(lines, [{"header": head}, {"key": "r1", "type": 2, "ranked": top}])
            self.assertEqual(set(json.loads(summary_path.read_text())), {"header", "groups"})
            with self.assertRaises(FileExistsError):
                write_run(head, results, summarise(results), Path(tmp))


class HeaderTests(unittest.TestCase):
    KEYS = {"command", "commit", "git_dirty", "sha256", "retriever", "tie_rule", "ks", "mrr_k", "band_edges",
            "metrics_version", "utc"}

    def head(self, status: str, **kwargs) -> dict:
        def git(args, **_):
            out = {"rev-parse": "abc123\n", "status": status}[args[1]]
            return subprocess.CompletedProcess(args, 0, stdout=out)

        with mock.patch("subprocess.run", side_effect=git):
            return header("spy", "rule", {"f": "h"}, **kwargs)

    def test_keys_and_values(self):
        h = self.head("")
        self.assertEqual(set(h), self.KEYS)
        self.assertEqual((h["commit"], h["git_dirty"], h["retriever"], h["tie_rule"], h["sha256"]),
                         ("abc123", False, "spy", "rule", {"f": "h"}))

    def test_non_empty_status_is_dirty(self):
        self.assertIs(self.head(" M src/x.py\n")["git_dirty"], True)

    def test_extra_is_kept_under_its_own_key(self):
        h = self.head("", extra={"versions": {"ext": "1.0"}})
        self.assertEqual(set(h), self.KEYS | {"extra"})
        self.assertEqual(h["extra"], {"versions": {"ext": "1.0"}})


class DevGuardTests(unittest.TestCase):
    """Each refusal comes from read_dev, before load builds any row; temporary files only."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def write(self, name, rows):
        path = self.dir / name
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return path, hashlib.sha256(path.read_bytes()).hexdigest()

    def golden_row(self, split):
        return {"id": "q1", "type": 2, "question": "q", "gold_source_doc_ids": ["d1"], "split": split}

    def test_accepts_an_allowed_dev_file(self):
        path, sha = self.write("dev.jsonl", [self.golden_row("dev")])
        self.assertEqual(len(read_dev(path, {path.resolve(): sha})), 1)

    def test_test_split_row_raises(self):
        path, sha = self.write("dev.jsonl", [self.golden_row("dev"), self.golden_row("test")])
        with self.assertRaisesRegex(ValueError, "not in the dev split"):
            read_dev(path, {path.resolve(): sha})

    def test_golden_row_without_split_raises(self):
        r = self.golden_row("dev")
        del r["split"]
        path, sha = self.write("dev.jsonl", [r])
        with self.assertRaisesRegex(ValueError, "not in the dev split"):
            read_dev(path, {path.resolve(): sha})

    def test_type6_row_with_test_split_raises(self):
        path, sha = self.write("dev-type6.jsonl", [{"id": "T1", "description": "d", "split": "test"}])
        with self.assertRaisesRegex(ValueError, "not in the dev split"):
            read_dev(path, {path.resolve(): sha})

    def test_wrong_hash_raises(self):
        path, sha = self.write("dev.jsonl", [self.golden_row("dev")])
        with self.assertRaisesRegex(ValueError, "sha256"):
            read_dev(path, {path.resolve(): "0" * 64})

    def test_path_outside_the_allowlist_is_refused_before_it_is_read(self):
        path, sha = self.write("test.jsonl", [self.golden_row("dev")])
        with mock.patch.object(Path, "read_bytes", side_effect=AssertionError("file was read")):
            with self.assertRaisesRegex(ValueError, "not an allowed dev row file"):
                read_dev(path, {(self.dir / "dev.jsonl").resolve(): sha})

    @unittest.skipUnless((REPO / "data/golden/manifest.json").exists()
                         and (REPO / "data/golden/dev-type6.manifest.json").exists(),
                         "data/golden/manifest.json or data/golden/dev-type6.manifest.json is absent")
    def test_default_allowlist_refuses_a_test_jsonl_path(self):
        path, _ = self.write("test.jsonl", [self.golden_row("dev")])
        with self.assertRaisesRegex(ValueError, "not an allowed dev row file"):
            load([path], index_dir=self.dir / "no-index")

    def test_load_refuses_before_reading_the_index(self):
        path, _ = self.write("dev.jsonl", [self.golden_row("test")])
        with self.assertRaisesRegex(ValueError, "not in the dev split"):
            load([path], {path.resolve(): hashlib.sha256(path.read_bytes()).hexdigest()}, self.dir / "no-index")


@unittest.skipUnless((REPO / "data/index/documents.jsonl").exists(), "data/index is absent")
class RealDataTests(unittest.TestCase):
    def test_type6_band_counts(self):
        rows, _, _ = load([TYPE6])
        self.assertEqual(Counter(r.get("band") for r in rows),
                         {"[0.01, 0.05)": 19, "[0.05, 0.1)": 13, "[0.1, inf)": 16})

    def test_margins_reproduce_type6_gate(self):
        docs = {d["doc_id"]: d for d in golden.read_jsonl(REPO / "data/index/documents.jsonl")}
        texts = {d["id"]: d["text"] for d in docs.values() if d["type"] in ("technique", "sub-technique")}
        descriptions = {r["id"]: r["description"] for r in golden.read_jsonl(REPO / TYPE6)}
        margins = type6_margins(descriptions, texts)
        for gate, passing in ((0.01, 48), (0.10, 16)):
            with self.subTest(gate=gate), mock.patch.object(golden, "TYPE6_GATE_MARGIN", gate):
                failed = {f["id"] for f in golden.type6_gate(descriptions, texts)}
                mine = {k for k, m in margins.items() if m >= gate}
                self.assertEqual((mine, len(mine)), (set(descriptions) - failed, passing))

    def test_dev_groups(self):
        rows, _, _ = load([DEV])
        self.assertEqual(Counter(r["group"] for r in rows),
                         {"1-id": 37, "1-no-id": 3, "2": 40, "3": 40, "4": 40, "5": 40, "7-no-gold": 35,
                          "7-revoked": 5})


if __name__ == "__main__":
    unittest.main()
