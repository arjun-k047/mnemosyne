"""Unit tests for mnemosyne.eval.cited_metrics on hand-built records and replies; no data files are read."""

import json
import unittest

from mnemosyne.eval.analysis import wilson
from mnemosyne.eval.cited_metrics import (ABSTAINED_UNCITED, INVALID, MALFORMED, MEASURED, NO_GOLD, RETRIEVER_MISSED,
                                          UNCITED, VALID, aggregate_abstention, aggregate_citations, row_result,
                                          set_metrics)
from mnemosyne.eval.dev_records import DevRecord

EXT = {"g1": "T1", "g2": "T2", "x1": "X1", "x2": "X2", "x3": "X3", "kev-1": "CVE-1", "nvd-1": "CVE-1"}
R = ("x1", "x2", "g1")


def rec(gold_doc_ids=("g1",), behavior="answer", gold="Alpha", key="q1", type_=1):
    return DevRecord(key, type_, "question?", tuple(gold_doc_ids), behavior, "t1_technique_name", "string", gold,
                     False, "group")


def reply(**fields):
    return json.dumps({"answer": "Alpha", "citations": [], "abstain": False} | fields)


def row(citations=(), record=None, presented=R, abstain=False, text=None):
    text = reply(citations=list(citations), abstain=abstain) if text is None else text
    return row_result(record or rec(), presented, text, "STOP", EXT)


def picked(actual, expected):
    """actual cut down to the keys of expected, nested dicts included; a missing key reads None."""
    if isinstance(expected, dict) and isinstance(actual, dict):
        return {k: picked(actual.get(k), v) for k, v in expected.items()}
    return actual


def rate(k, n):
    return {"k": k, "n": n, "value": k / n if n else None, "wilson95": wilson(k, n)}


class ValidityTests(unittest.TestCase):
    def test_every_presented_passage_cited_is_valid(self):
        r = row(["D1", "D2", "D3"])
        self.assertEqual((r.get("validity"), r.get("citations"), r.get("invalid_citations")), (VALID, 3, 0))

    def test_strict_subset_is_valid(self):
        self.assertEqual(row(["D3"]).get("validity"), VALID)

    def test_one_citation_outside_the_presented_passages_is_invalid(self):
        r = row(["D1", "D4"])
        self.assertEqual((r.get("validity"), r.get("citations"), r.get("invalid_citations")), (INVALID, 2, 1))

    def test_no_citations_is_uncited_or_abstained_uncited(self):
        self.assertEqual(row([]).get("validity"), UNCITED)
        self.assertEqual(row([], abstain=True).get("validity"), ABSTAINED_UNCITED)

    def test_aggregate_counts_and_rates(self):
        rows = [row(["D1", "D2", "D3"]), row(["D3"]), row(["D1", "D4", "D9"]), row([]), row([], abstain=True),
                row(text="{")]
        want = {"n": 6,
                "validity": {VALID: 2, INVALID: 1, UNCITED: 1, ABSTAINED_UNCITED: 1, MALFORMED: 1,
                             "rate": rate(2, 4)},
                "invalid_citations": rate(2, 7)}
        self.assertEqual(picked(aggregate_citations(rows), want), want)


class SetMetricTests(unittest.TestCase):
    def test_hand_sets(self):
        self.assertEqual(set_metrics({"a", "b", "c", "d"}, {"a", "b", "c"}, {"a", "e"}),
                         {"hit": 1.0, "precision": 1 / 3, "recall": 1 / 2, "reachable_recall": 1.0})

    def test_reachable_recall_counts_only_gold_in_r(self):
        self.assertEqual(set_metrics({"a", "b", "e"}, {"a"}, {"a", "e", "f", "g"}),
                         {"hit": 1.0, "precision": 1.0, "recall": 1 / 4, "reachable_recall": 1 / 2})

    def test_empty_denominators_are_none(self):
        self.assertEqual(set_metrics({"a"}, {"a"}, {"z"}),
                         {"hit": 0.0, "precision": 0.0, "recall": 0.0, "reachable_recall": None})
        self.assertEqual(set_metrics({"a"}, set(), {"a"}),
                         {"hit": 0.0, "precision": None, "recall": 0.0, "reachable_recall": 0.0})
        self.assertEqual(set_metrics({"a"}, {"a"}, set()),
                         {"hit": 0.0, "precision": 0.0, "recall": None, "reachable_recall": None})

    def test_row_status_no_gold_and_retriever_missed(self):
        self.assertEqual(row(["D1"], record=rec(gold_doc_ids=())).get("document"), {"status": NO_GOLD})
        self.assertEqual(row(["D1"], record=rec(gold_doc_ids=("g2",))).get("document"), {"status": RETRIEVER_MISSED})

    def test_row_measured_at_document_level(self):
        self.assertEqual(row(["D1", "D3"], record=rec(gold_doc_ids=("g1", "g2"))).get("document"),
                         {"status": MEASURED, "hit": 1.0, "precision": 1 / 2, "recall": 1 / 2,
                          "reachable_recall": 1.0})


class IdLevelTests(unittest.TestCase):
    def test_kev_and_nvd_documents_of_one_cve_count_as_one(self):
        r = row(["D1", "D2"], record=rec(gold_doc_ids=("kev-1",)), presented=("kev-1", "nvd-1", "x1"))
        self.assertEqual((r.get("document"), r.get("id")),
                         ({"status": MEASURED, "hit": 1.0, "precision": 1 / 2, "recall": 1.0,
                           "reachable_recall": 1.0},
                          {"status": MEASURED, "hit": 1.0, "precision": 1.0, "recall": 1.0,
                           "reachable_recall": 1.0}))

    def test_two_gold_documents_of_one_cve_are_one_gold_id(self):
        r = row(["D2"], record=rec(gold_doc_ids=("kev-1", "nvd-1")), presented=("kev-1", "nvd-1"))
        self.assertEqual((r.get("document", {}).get("recall"), r.get("id", {}).get("recall")), (1 / 2, 1.0))

    def test_retriever_missed_at_document_level_can_be_measured_at_id_level(self):
        r = row(["D1"], record=rec(gold_doc_ids=("kev-1",)), presented=("nvd-1",))
        self.assertEqual((r.get("document"), r.get("id", {}).get("status")), ({"status": RETRIEVER_MISSED}, MEASURED))


class MalformedTests(unittest.TestCase):
    def test_malformed_row_has_no_prediction(self):
        r = row(text="not json")
        self.assertEqual((r.get("malformed"), r.get("validity"), r.get("citations"), r.get("document")),
                         ("not_json", MALFORMED, 0,
                          {"status": MEASURED, "hit": 0.0, "precision": None, "recall": 0.0,
                           "reachable_recall": 0.0}))

    def test_deeply_nested_reply_is_malformed_in_flag_and_score(self):
        deep = 100_000
        nested = {"array": "[" * deep + "]" * deep, "object": '{"a": ' * deep + "0" + "}" * deep}
        nested |= {f"answer {k}": '{"answer": ' + v + ', "citations": [], "abstain": false}'
                   for k, v in list(nested.items())}
        for name, text in nested.items():
            for fr, reason in (("STOP", "not_json"), ("MAX_TOKENS", "finish_reason")):
                for record in (rec(), abstain_rec(), marker_rec()):
                    with self.subTest(name, finish_reason=fr, behavior=record.expected_behavior):
                        try:
                            r = row_result(record, R, text, fr, EXT)
                        except RecursionError:
                            self.fail("row_result raised RecursionError")
                        self.assertEqual((r["malformed"], r["validity"], r["score"]["outcome"]),
                                         (reason, MALFORMED, MALFORMED))

    def test_malformed_rows_stay_in_every_denominator(self):
        rows = [row(["D3"]), row(text="not json"), row(text=reply(citations=["D3"], confidence=1)),
                row(["D1"], record=rec(gold_doc_ids=())), row(["D1"], record=rec(gold_doc_ids=("g2",)))]
        level = {"n": 3, "malformed": 2, "no_gold": 1, "retriever_missed": 1, "hit": rate(1, 3),
                 "precision": {"mean": 1.0, "n": 1, "undefined": 2}, "recall": {"mean": 1 / 3, "n": 3},
                 "reachable_recall": {"mean": 1 / 3, "n": 3}}
        want = {"n": 5, "validity": {VALID: 3, MALFORMED: 2, "rate": rate(3, 5)}, "document": level, "id": level}
        self.assertEqual(picked(aggregate_citations(rows), want), want)


class ScoreTests(unittest.TestCase):
    def test_row_carries_the_scoring_outcome(self):
        self.assertEqual(row(["D3"]).get("score", {}).get("outcome"), "correct")
        self.assertEqual(row(["D3"], text=reply(answer="Beta")).get("score", {}).get("outcome"), "incorrect")
        self.assertEqual(row(text="{").get("score", {}).get("outcome"), "malformed")
        self.assertEqual((row().get("key"), row().get("type"), row().get("expected_behavior")), ("q1", 1, "answer"))

    def test_a_reply_the_parser_rejects_scores_malformed(self):
        # score() alone reads this reply as a correct answer; the extra key makes it malformed for the parser.
        r = row(text=reply(citations=["D3"], confidence=1))
        self.assertEqual((r.get("malformed"), r.get("score")),
                         ("unknown_field", {"outcome": "malformed", "precision": None, "recall": None,
                                            "truncated": False, "stopped_early": False}))
        self.assertEqual(row(["D3"]).get("score", {}).get("outcome"), "correct")

    def test_aggregates_agree_with_the_row_score_on_a_rejected_reply(self):
        extra = reply(citations=["D3"], confidence=1)
        rows = [row(["D3"]), row(text=extra), row(record=abstain_rec(), text=reply(answer="", abstain=True)),
                row(record=abstain_rec(), text=reply(answer="", abstain=True, confidence=1)),
                row(record=marker_rec(), text=reply(answer="deprecated", confidence=1))]
        outcomes = [r.get("score", {}).get("outcome") for r in rows]
        self.assertEqual(outcomes, ["correct", "malformed", "correct_abstain", "malformed", "malformed"])
        cit, ab = aggregate_citations(rows), aggregate_abstention(rows)
        self.assertEqual(cit["validity"][MALFORMED], outcomes.count("malformed"))
        want = {"abstain_expected": {"n": 2, "correct": 1, "fabricated": 0, "malformed": 1},
                "over_abstention": {"n": 2, "malformed": 1, "abstained": rate(0, 2)},
                "unreachable_in_pure_rag": {"n": 1, "marker_asserted": 0, "malformed": 1}}
        self.assertEqual(picked(ab, want), want)


def abstain_rec(key="q7"):
    return rec(gold_doc_ids=(), behavior="abstain", gold=None, key=key, type_=7)


def marker_rec(key="q7m"):
    return rec(gold_doc_ids=(), behavior="marker", gold={"status": "deprecated"}, key=key, type_=7)


class AbstentionTests(unittest.TestCase):
    def test_row_carries_abstain(self):
        self.assertEqual([row(abstain=a).get("abstain") for a in (True, False)], [True, False])
        self.assertIsNone(row(text="{").get("abstain", "missing"))

    def test_over_abstention_split_by_gold_in_r(self):
        rows = [row(["D3"], abstain=True),
                row([], record=rec(gold_doc_ids=("g2",)), abstain=True),
                row([], record=rec(gold_doc_ids=()), abstain=True),
                row(["D3"]),
                row(text=reply(abstain=True, confidence=1))]
        want = {"over_abstention": {"n": 5, "malformed": 1, "abstained": rate(3, 5), "unjustified": rate(1, 5),
                                    "justified": rate(2, 5), "retriever_missed": 1}}
        self.assertEqual(picked(aggregate_abstention(rows), want), want)

    def test_abstain_expected_correct_fabricated_and_malformed(self):
        rows = [row(record=abstain_rec(), text=reply(answer="", abstain=True)),
                row(record=abstain_rec(), text=reply(answer="Alpha")),
                row(record=abstain_rec(), text=reply(answer="", abstain=True, confidence=1)),
                row(record=abstain_rec(), text="not json")]
        want = {"abstain_expected": {"n": 4, "correct": 1, "fabricated": 1, "malformed": 2, "rate": rate(1, 4)}}
        self.assertEqual(picked(aggregate_abstention(rows), want), want)

    def test_marker_rows_are_counted_apart_and_never_in_a_rate(self):
        markers = [row(record=marker_rec(), text=reply(answer="deprecated")),
                   row(record=marker_rec(), text=reply(answer="", abstain=True)),
                   row(record=marker_rec(), text="not json")]
        rows = [row(record=abstain_rec(), text=reply(answer="", abstain=True)), row(["D3"]), *markers]
        want = {"abstain_expected": {"n": 1, "correct": 1, "rate": rate(1, 1)},
                "over_abstention": {"n": 1, "abstained": rate(0, 1)},
                "unreachable_in_pure_rag": {"n": 3, "marker_asserted": 1, "marker_not_asserted": 1, "malformed": 1}}
        self.assertEqual(picked(aggregate_abstention(rows), want), want)


class MetricsVersionTests(unittest.TestCase):
    def test_metrics_version_is_pinned_in_the_retrieval_format(self):
        import mnemosyne.eval.cited_metrics as cm

        version = getattr(cm, "METRICS_VERSION", None)
        self.assertIsNotNone(version, "cited_metrics.METRICS_VERSION is missing")
        self.assertEqual(version, "cited-metrics-1: citation validity, invalid citation rate, hit, precision, recall "
                                  "and reachable recall; abstention; document and id level")


if __name__ == "__main__":
    unittest.main()
