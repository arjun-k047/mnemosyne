"""Unit tests for mnemosyne.eval.dev_records; synthetic rows and temporary files, plus one check on the real dev
files."""

import hashlib
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest import mock

from mnemosyne.eval import dev_records
from mnemosyne.eval.dev_records import DevRecord, load_records, scoring_input
from mnemosyne.eval.retrieval_run import DEV, TYPE6, load
from mnemosyne.eval.scoring import score

REPO = Path(__file__).resolve().parents[1]


def golden(type_, key, behavior="answer", template="t2_x", answer_type="string", gold="g", enumeration=False,
           doc_ids=("d1",)):
    return {"id": key, "type": type_, "template_id": template, "question": f"question {key}?", "gold": gold,
            "expected_behavior": behavior, "enumeration": enumeration, "gold_source_doc_ids": list(doc_ids),
            "answer_type": answer_type, "split": "dev"}


TYPE6_ROW = {"id": "T9001.002", "name": "n", "description": "a described technique", "stratum": "s", "tactic": "t"}
DOCS = [{"doc_id": "sub-technique:T9001.002", "id": "T9001.002", "type": "sub-technique", "text": "x"},
        {"doc_id": "technique:T9001", "id": "T9001", "type": "technique", "text": "y"}]


class Fixture(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        (self.dir / "documents.jsonl").write_text("".join(json.dumps(d) + "\n" for d in DOCS))
        patcher = mock.patch.object(dev_records, "verify_index", return_value={})
        patcher.start()
        self.addCleanup(patcher.stop)

    def records(self, files):
        """Records for {path: rows}, with read_dev replaced by a spy that returns the given rows."""
        spy = mock.Mock(side_effect=lambda p, allowed: files[p])
        with mock.patch.object(dev_records, "read_dev", spy):
            out = load_records(list(files), {}, self.dir)
        return out, spy


class FieldMappingTests(Fixture):
    def test_answer_row_copies_scoring_fields(self):
        row = golden(2, "q2", template="t2_y", answer_type="string_set", gold=["a", "b"], enumeration=True,
                     doc_ids=("d1", "d2"))
        recs, _ = self.records({Path("a.jsonl"): [row]})
        self.assertEqual(recs, [DevRecord("q2", 2, "question q2?", ("d1", "d2"), "answer", "t2_y", "string_set",
                                          ["a", "b"], True, group="2")])

    def test_each_golden_type_maps_its_own_fields(self):
        for t in (1, 2, 3, 4, 5):
            with self.subTest(type=t):
                row = golden(t, f"q{t}", template=f"t{t}_z", answer_type="number", gold=t, doc_ids=(f"d{t}",))
                recs, _ = self.records({Path("a.jsonl"): [row]})
                group = "1-no-id" if t == 1 else str(t)
                self.assertEqual(recs, [DevRecord(f"q{t}", t, f"question q{t}?", (f"d{t}",), "answer", f"t{t}_z",
                                                  "number", t, False, group=group)])
                self.assertEqual((recs[0].group, recs[0].stratum, recs[0].band), (group, None, None))

    def test_type1_group_follows_the_id_pattern(self):
        recs, _ = self.records({Path("a.jsonl"): [golden(1, "qi") | {"question": "What is T2059?"}]})
        self.assertEqual([r.group for r in recs], ["1-id"])

    def test_type7_abstain_and_marker_rows(self):
        abstain = golden(7, "q7a", "abstain", "t7_unknown_cve", "string", {"abstain": True}, doc_ids=())
        marker = golden(7, "q7m", "marker", "t7_revoked_one_hop", "marker",
                        {"status": "revoked", "replacement": "T1"}, doc_ids=("d7",))
        recs, _ = self.records({Path("a.jsonl"): [abstain, marker]})
        self.assertEqual(recs, [
            DevRecord("q7a", 7, "question q7a?", (), "abstain", "t7_unknown_cve", "string", {"abstain": True}, False,
                      group="7-no-gold"),
            DevRecord("q7m", 7, "question q7m?", ("d7",), "marker", "t7_revoked_one_hop", "marker",
                      {"status": "revoked", "replacement": "T1"}, False, group="7-revoked")])
        self.assertEqual([(r.stratum, r.band) for r in recs], [(None, None), (None, None)])

    def test_type6_row_gets_fixed_scoring_values(self):
        recs, _ = self.records({Path("b.jsonl"): [TYPE6_ROW]})
        self.assertEqual(recs, [DevRecord("T9001.002", 6, "a described technique", ("sub-technique:T9001.002",),
                                          "answer", "t6_description_to_id", "string", "T9001.002", False,
                                          group="6", stratum="s", band=None)])

    def test_records_keep_file_order(self):
        files = {Path("a.jsonl"): [golden(3, "qb"), golden(1, "qa")], Path("b.jsonl"): [TYPE6_ROW]}
        recs, _ = self.records(files)
        self.assertEqual([r.key for r in recs], ["qb", "qa", "T9001.002"])

    def test_record_is_frozen(self):
        recs, _ = self.records({Path("a.jsonl"): [golden(2, "q")]})
        self.assertEqual(len(recs), 1)
        with self.assertRaises(AttributeError):
            recs[0].gold = "other"


class SourceTests(Fixture):
    def test_rows_come_only_from_read_dev(self):
        files = {Path("a.jsonl"): [golden(2, "q")], Path("b.jsonl"): [TYPE6_ROW]}
        opened = []
        real_open = Path.open

        def spy_open(self, *a, **k):
            opened.append(self)
            return real_open(self, *a, **k)

        no_read = mock.Mock(side_effect=AssertionError("file read outside read_dev"))
        with mock.patch.object(Path, "open", spy_open), mock.patch.object(Path, "read_bytes", no_read), \
                mock.patch.object(Path, "read_text", no_read):
            recs, spy = self.records(files)
        self.assertEqual([c.args[0] for c in spy.call_args_list], list(files))
        self.assertEqual(opened, [self.dir / "documents.jsonl"])
        self.assertEqual(len(recs), 2)

    def test_path_outside_the_allowlist_raises_unopened(self):
        path = self.dir / "test.jsonl"
        path.write_text(json.dumps(golden(2, "q")) + "\n")
        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        with mock.patch.object(Path, "read_bytes", side_effect=AssertionError("file was read")), \
                mock.patch.object(Path, "open", side_effect=AssertionError("file was opened")):
            with self.assertRaisesRegex(ValueError, "not an allowed dev row file"):
                load_records([path], {(self.dir / "dev.jsonl").resolve(): sha}, self.dir)


# The loader needs the index for type 6 gold documents, as load() does; both are present in the main checkout.
@unittest.skipUnless((REPO / DEV).exists() and (REPO / "data/index/documents.jsonl").exists(),
                     "dev file or data/index is absent")
class RealDevTests(unittest.TestCase):
    def test_real_dev_records(self):
        recs = load_records()
        self.assertEqual(len(recs), 288)
        self.assertEqual(Counter(r.type for r in recs), {1: 40, 2: 40, 3: 40, 4: 40, 5: 40, 6: 48, 7: 40})
        seven = [r for r in recs if r.type == 7]
        self.assertEqual(Counter(r.expected_behavior for r in seven), {"abstain": 30, "marker": 10})
        templates = {"abstain": {"t7_ambiguous_id": 4, "t7_post_snapshot_kev": 10, "t7_unknown_attack_id": 10,
                                 "t7_unknown_cve": 6},
                     "marker": {"t7_deprecated_id": 5, "t7_revoked_one_hop": 4, "t7_revoked_two_hop": 1}}
        for behavior, counts in templates.items():
            with self.subTest(behavior=behavior):
                self.assertEqual(Counter(r.template_id for r in seven if r.expected_behavior == behavior), counts)
        rows, _, _ = load([DEV, TYPE6])
        self.assertTrue(len(rows) == len(recs) and all(
            r["key"] == rec.key and tuple(r["gold"]) == rec.gold_doc_ids for r, rec in zip(rows, recs)))
        self.assertTrue(all(r["group"] == rec.group and r.get("stratum") == rec.stratum
                            for r, rec in zip(rows, recs)))
        # _row gives no band; load() adds it afterwards from the type 6 margins.
        self.assertTrue(all(rec.band is None for rec in recs))


def reply(answer, abstain=False):
    return json.dumps({"answer": answer, "abstain": abstain})


def wrong(gold):
    """An answer of the gold's shape that matches no gold value."""
    if isinstance(gold, list):
        return ["zzz-wrong"]
    if isinstance(gold, dict):
        return {k: "zzz-wrong" for k in gold}
    if isinstance(gold, (int, float)) and not isinstance(gold, bool):
        return gold + 1
    return "zzz-wrong"


class ScoringInputTests(unittest.TestCase):
    def test_keys_are_exactly_what_score_reads(self):
        rec = DevRecord("k", 2, "q", ("d",), "answer", "t2_x", "number", 3, False, group="2")
        self.assertEqual(scoring_input(rec),
                         {"expected_behavior": "answer", "gold": 3, "template_id": "t2_x", "answer_type": "number"})

    def test_hand_written_answer_types(self):
        cases = [("string_set", "t2_a", ["A b", "c"], ["c", "a  B"]), ("id_set", "t2_b", ["T1", "T2"], ["t2", "T1"]),
                 ("pair_list", "t2_c", [["T1", "2020-01-02"]], [["t1", "2020-01-02T00:00:00Z"]]),
                 ("object", "t5_d", {"n": 7.5, "d": "2021-03-04"}, {"n": "7.50", "d": "2021-03-04"}),
                 ("date", "t3_e", "2022-05-06", "2022-05-06"), ("number", "t4_f", 9.8, "9.80"),
                 ("string", "t6_description_to_id", "T2059.001", " t2059.001 ")]
        for at, template, gold, answer in cases:
            with self.subTest(answer_type=at):
                rec = DevRecord("k", 2, "q", (), "answer", template, at, gold, False, group="2")
                self.assertEqual(score(scoring_input(rec), reply(answer))["outcome"], "correct")
                self.assertEqual(score(scoring_input(rec), reply(wrong(gold)))["outcome"], "incorrect")


@unittest.skipUnless((REPO / DEV).exists() and (REPO / "data/index/documents.jsonl").exists(),
                     "dev file or data/index is absent")
class RealScoringTests(unittest.TestCase):
    """Synthetic replies built from each real record's own gold; only outcome counts are compared."""

    @classmethod
    def setUpClass(cls):
        cls.recs = load_records()

    def outcomes(self, behavior, make):
        return Counter(score(scoring_input(r), make(r))["outcome"] for r in self.recs
                       if r.expected_behavior == behavior)

    def test_every_answer_row_scores_its_gold_correct_and_a_wrong_answer_incorrect(self):
        n = sum(r.expected_behavior == "answer" for r in self.recs)
        self.assertEqual(n, 248)
        self.assertEqual(self.outcomes("answer", lambda r: reply(r.gold)), {"correct": n})
        self.assertEqual(self.outcomes("answer", lambda r: reply(wrong(r.gold))), {"incorrect": n})

    def test_abstain_rows(self):
        self.assertEqual(self.outcomes("abstain", lambda r: reply("", True)), {"correct_abstain": 30})
        self.assertEqual(self.outcomes("abstain", lambda r: reply("zzz-wrong")), {"fabricated": 30})

    def test_marker_rows(self):
        def asserted(r):
            return {"status": r.gold["status"], "replacement": r.gold.get("replacement")}

        def sentence(r):
            repl = r.gold.get("replacement")
            return f"This identifier is {r.gold['status']}" + (f"; use {repl} instead." if repl else ".")

        for make, want in ((lambda r: reply(asserted(r)), "marker_asserted"),
                           (lambda r: reply(sentence(r)), "marker_asserted"),
                           (lambda r: reply("zzz-wrong"), "marker_not_asserted")):
            with self.subTest(want=want):
                self.assertEqual(self.outcomes("marker", make), {want: 10})

    def test_type6_gold_id_correct_and_another_id_incorrect(self):
        six = [r for r in self.recs if r.type == 6]
        # A type 6 key is the row id, the answer the description asks for.
        ids = [r.key for r in six]
        self.assertEqual(len(set(ids)), 48)
        right = Counter(score(scoring_input(r), reply(r.key))["outcome"] for r in six)
        other = Counter(score(scoring_input(r), reply(ids[i - 1]))["outcome"] for i, r in enumerate(six))
        self.assertEqual((right, other), ({"correct": 48}, {"incorrect": 48}))


if __name__ == "__main__":
    unittest.main()
