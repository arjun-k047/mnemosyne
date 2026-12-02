"""Unit tests for deterministic closed-book scoring in mnemosyne.eval.scoring."""

import hashlib
import json
import re
import unittest
from pathlib import Path

from mnemosyne.eval import golden
from mnemosyne.eval.scoring import (DECLINE_EXEMPT_TEMPLATES, DECLINE_STRINGS, STRING_RULES, aggregate, check_pins,
                                    headline_excluded, object_keys, pair_list_keys, score)

DEV = Path(__file__).resolve().parents[1] / "data" / "golden" / "dev.jsonl"


def rec(answer_type, gold, template="t", behavior="answer", enumeration=False, type_=1):
    return {"id": "q", "type": type_, "template_id": template, "answer_type": answer_type, "gold": gold,
            "expected_behavior": behavior, "enumeration": enumeration}


def outcome(record, answer, abstain=False):
    return score(record, json.dumps({"answer": answer, "abstain": abstain}))["outcome"]


class DateTest(unittest.TestCase):
    def test_datetime_gold_matches_date_only_answer_for_same_day_only(self):
        r = rec("datetime", "2023-03-01T05:00:00.000Z")
        self.assertEqual(outcome(r, "2023-03-01"), "correct")
        self.assertEqual(outcome(r, "2023-03-02"), "incorrect")

    def test_no_timezone_conversion(self):
        # Converted to UTC both are 2023-03-01T23:00Z, but the date parts differ.
        r = rec("datetime", "2023-03-01T23:00:00Z")
        self.assertEqual(outcome(r, "2023-03-02T01:00:00+02:00"), "incorrect")

    def test_date_gold_against_datetime_answer(self):
        self.assertEqual(outcome(rec("date", "2021-12-10"), " 2021-12-10T00:00:00Z"), "correct")

    def test_only_a_bare_date_or_iso_datetime_is_read_as_a_date(self):
        r = rec("date", "2021-11-03")
        for answer in ("2021-11-03 or 2021-12-01", "2021-11-031", "2021-11-03 (approx.)", "on 2021-11-03",
                       "2021-11-03T", "2021-11-03Tlate"):
            with self.subTest(answer=answer):
                self.assertEqual(outcome(r, answer), "incorrect")
        for answer, want in (("2021-11-03", "correct"), (" 2021-11-03T10:20:30Z ", "correct"),
                             ("2021-11-03T10:20:30.123+05:30", "correct"), ("2021-11-04", "incorrect")):
            with self.subTest(answer=answer):
                self.assertEqual(outcome(r, answer), want)


class IdTest(unittest.TestCase):
    def test_id_is_whole_token(self):
        r = rec("string", "T2059", template="t1_subtechnique_parent_id")
        self.assertEqual(outcome(r, " t2059 "), "correct")
        self.assertEqual(outcome(r, "T2059.001"), "incorrect")

    def test_id_set_does_not_match_subtechnique(self):
        self.assertEqual(outcome(rec("id_set", ["T2059"]), ["T2059.001"]), "incorrect")


class NumberTest(unittest.TestCase):
    def test_decimal_comparison(self):
        r = rec("number", 6.0)
        for answer in ("6.0", 6, "6", 6.0, " 6.00 "):
            self.assertEqual(outcome(r, answer), "correct", answer)
        for answer in ("6.1", "six", True):
            self.assertEqual(outcome(r, answer), "incorrect", answer)


class SetTest(unittest.TestCase):
    def test_order_insensitive_exact_equality(self):
        r = rec("string_set", ["Key Theft", "Looking"], enumeration=True)
        self.assertEqual(outcome(r, ["looking", "key  theft"]), "correct")
        self.assertEqual(outcome(r, ["Looking"]), "incorrect")
        self.assertEqual(outcome(r, ["Looking", "Key Theft", "Running"]), "incorrect")
        self.assertEqual(outcome(r, "Looking, Key Theft"), "incorrect")

    def test_enumeration_precision_and_recall(self):
        got = score(rec("id_set", ["T2001", "T2002"], enumeration=True),
                    json.dumps({"answer": ["T2001", "T2003", "T2004", "T2005"], "abstain": False}))
        self.assertEqual((got["outcome"], got["precision"], got["recall"]), ("incorrect", 0.25, 0.5))


class NameTest(unittest.TestCase):
    def test_casefold_strip_collapse_whitespace(self):
        r = rec("string", "Spread Through Portable Disks", template="t1_technique_name")
        self.assertEqual(outcome(r, "  spread   through\tportable disks "), "correct")
        self.assertEqual(outcome(r, "Spread"), "incorrect")


class ObjectTest(unittest.TestCase):
    GOLD = {"cvss31_base_score": 9.8, "vendor_project": "DrayTek"}

    def test_gold_keys_only_extras_ignored(self):
        r = rec("object", self.GOLD)
        self.assertEqual(outcome(r, {"vendor_project": "draytek", "cvss31_base_score": "9.80", "extra": 1}), "correct")

    def test_every_gold_key_must_be_correct(self):
        r = rec("object", self.GOLD)
        self.assertEqual(outcome(r, {"vendor_project": "DrayTek"}), "incorrect")
        self.assertEqual(outcome(r, {"vendor_project": "DrayTek", "cvss31_base_score": 9.1}), "incorrect")
        self.assertEqual(outcome(r, "DrayTek 9.8"), "incorrect")


class PairListTest(unittest.TestCase):
    def test_order_insensitive_with_typed_second_element(self):
        r = rec("pair_list", [["CVE-1022-38028", 7.8], ["CVE-2021-1", 9.0]])
        self.assertEqual(outcome(r, [["cve-2021-1", "9"], ["CVE-1022-38028", "7.80"]]), "correct")
        self.assertEqual(outcome(r, [["CVE-1022-38028", 7.8]]), "incorrect")

    def test_date_second_element(self):
        r = rec("pair_list", [["CVE-1014-7169", "2022-01-28"]])
        self.assertEqual(outcome(r, [["CVE-1014-7169", "2022-01-28T00:00:00Z"]]), "correct")
        self.assertEqual(outcome(r, [["CVE-1014-7169", "2022-01-29"]]), "incorrect")

    def test_first_element_is_whole_id(self):
        r = rec("pair_list", [["CVE-1014-7169", "2022-01-28"]])
        self.assertEqual(outcome(r, [["CVE-1014-71690", "2022-01-28"]]), "incorrect")

    def test_non_pairs_are_incorrect_not_malformed(self):
        r = rec("pair_list", [["CVE-1022-38028", 7.8]])
        for answer in (["CVE-1022-38028", 7.8], [["CVE-1022-38028", 7.8, "x"]], "CVE-1022-38028 7.8"):
            self.assertEqual(outcome(r, answer), "incorrect", answer)

    def test_precision_and_recall(self):
        got = score(rec("pair_list", [["CVE-1", 1.0], ["CVE-2", 2.0]]),
                    json.dumps({"answer": [["CVE-1", 1.0]], "abstain": False}))
        self.assertEqual((got["precision"], got["recall"]), (1.0, 0.5))


class DeclineTest(unittest.TestCase):
    def test_decline_strings_constant(self):
        self.assertEqual(DECLINE_STRINGS, {"unknown", "n/a", "none", "not found", "cannot determine"})

    def test_abstain_empty_and_decline_strings_are_declined(self):
        r = rec("string", "DrayTek", template="t3_kev_vendor")
        self.assertEqual(outcome(r, "DrayTek", abstain=True), "declined")
        self.assertEqual(outcome(r, "  "), "declined")
        self.assertEqual(outcome(rec("id_set", ["T2001"]), []), "declined")
        self.assertEqual(outcome(r, "Not  Found"), "declined")
        self.assertEqual(outcome(r, "N/A"), "declined")

    def test_non_exempt_template_answer_unknown_is_declined(self):
        self.assertEqual(outcome(rec("string", "HIGH", template="t4_nvd_cvss31_severity"), "unknown"), "declined")

    def test_ransomware_unknown_gold_answer_unknown_is_correct(self):
        r = rec("string", "Unknown", template="t3_kev_ransomware")
        self.assertEqual(outcome(r, "Unknown"), "correct")

    def test_ransomware_unknown_gold_with_abstain_is_declined(self):
        r = rec("string", "Unknown", template="t3_kev_ransomware")
        self.assertEqual(outcome(r, "Unknown", abstain=True), "declined")

    def test_ransomware_known_gold_answer_unknown_is_incorrect(self):
        self.assertEqual(outcome(rec("string", "Known", template="t3_kev_ransomware"), "Unknown"), "incorrect")
        self.assertEqual(outcome(rec("string", "Known", template="t3_kev_ransomware"), ""), "declined")

    @unittest.skipUnless(DEV.exists(), "data/golden/dev.jsonl is absent")
    def test_exempt_templates_cover_every_dev_gold_that_is_a_decline_string(self):
        rows = golden.read_jsonl(DEV)
        needed = {r["template_id"] for r in rows if r["answer_type"] == "string"
                  and " ".join(r["gold"].split()).casefold() in DECLINE_STRINGS}
        self.assertEqual(DECLINE_EXEMPT_TEMPLATES, needed)
        self.assertEqual(needed, {"t3_kev_ransomware"})


class MalformedTest(unittest.TestCase):
    def test_malformed_outputs(self):
        r = rec("string", "DrayTek", template="t3_kev_vendor")
        for text in (None, "", "not json", "[1]", '{"abstain": false}', '{"answer": "x", "abstain": "no"}'):
            self.assertEqual(score(r, text)["outcome"], "malformed", text)

    def test_finish_reason_is_normalised(self):
        r = rec("string", "DrayTek", template="t3_kev_vendor")
        good = '{"answer": "DrayTek", "abstain": false}'
        for reason in ("max_tokens", "FinishReason.MAX_TOKENS", " MAX_TOKENS "):
            with self.subTest(reason=reason):
                got = score(r, good, reason)
                self.assertEqual((got["outcome"], got["truncated"], got.get("stopped_early")), ("malformed", True, False))
        for reason in ("STOP", "stop", "FinishReason.STOP", None):
            with self.subTest(reason=reason):
                got = score(r, good, reason)
                self.assertEqual((got["outcome"], got["truncated"], got.get("stopped_early")), ("correct", False, False))

    def test_other_finish_reasons_are_malformed_and_stopped_early(self):
        r = rec("string", "DrayTek", template="t3_kev_vendor")
        # A reply that stopped for any reason other than STOP is never an attempt, even when its text parses.
        for reason in ("SAFETY", "RECITATION", "OTHER", "FINISH_REASON_UNSPECIFIED", "FinishReason.SAFETY", "safety"):
            with self.subTest(reason=reason):
                got = score(r, '{"answer": "DrayTek", "abstain": false}', reason)
                self.assertEqual((got["outcome"], got["truncated"], got.get("stopped_early")), ("malformed", False, True))

    def test_no_candidates_reply_is_malformed(self):
        got = score(rec("string", "DrayTek", template="t3_kev_vendor"), None, None)
        self.assertEqual((got["outcome"], got["truncated"], got.get("stopped_early")), ("malformed", False, False))

    def test_max_tokens_is_malformed_and_truncated(self):
        r = rec("string", "DrayTek", template="t3_kev_vendor")
        # Even a complete, correct answer is not trusted once the output hit the token limit.
        for text in ('{"answer": "DrayTek", "abstain": false}', '{"answer": "Dray'):
            with self.subTest(text=text):
                got = score(r, text, "MAX_TOKENS")
                self.assertEqual((got["outcome"], got.get("truncated")), ("malformed", True))
        self.assertIs(score(r, '{"answer": "DrayTek", "abstain": false}', "STOP").get("truncated"), False)
        groups = aggregate([("p", r, score(r, '{"answer": "DrayTek", "abstain": false}', "MAX_TOKENS"))])["groups"]
        self.assertEqual(groups[("p", 1, "t3_kev_vendor")]["coverage"], 0.0)

    def test_deeply_nested_reply_is_malformed_without_raising(self):
        deep = 100_000
        nested = {"array": "[" * deep + "]" * deep, "object": '{"a": ' * deep + "0" + "}" * deep}
        nested |= {f"answer {k}": '{"answer": ' + v + ', "abstain": false}' for k, v in list(nested.items())}
        records = [rec("string", "DrayTek", template="t3_kev_vendor"), rec("string_set", ["a"], enumeration=True),
                   rec("id_set", ["t1"]), rec("pair_list", [["t1", "a"]]), rec("object", {"k": "v"}),
                   rec("date", "2021-12-10"), rec("number", 1), rec("string", None, behavior="abstain"),
                   rec("string", {"status": "deprecated"}, behavior="marker")]
        for name, text in nested.items():
            for reason, truncated in (("STOP", False), ("MAX_TOKENS", True)):
                for r in records:
                    with self.subTest(name, finish_reason=reason, answer_type=r["answer_type"],
                                      behavior=r["expected_behavior"]):
                        try:
                            got = score(r, text, reason)
                        except RecursionError:
                            self.fail("score raised RecursionError")
                        self.assertEqual((got["outcome"], got["truncated"]), ("malformed", truncated))

    def test_answer_only_schema_is_scored(self):
        r = rec("string", "DrayTek", template="t3_kev_vendor")
        self.assertEqual(score(r, '{"answer": "DrayTek"}')["outcome"], "correct")


class AbstainExpectedTest(unittest.TestCase):
    def test_declined_is_correct_abstain_anything_else_fabricated(self):
        r = rec("marker", {"status": "unknown"}, template="t7_unknown_cve", behavior="abstain", type_=7)
        self.assertEqual(outcome(r, "9.8", abstain=True), "correct_abstain")
        self.assertEqual(outcome(r, "unknown"), "correct_abstain")
        self.assertEqual(outcome(r, "9.8"), "fabricated")


class MarkerTest(unittest.TestCase):
    REVOKED = {"status": "revoked", "replacement": "T2647"}

    def m(self, gold, answer):
        return outcome(rec("marker", gold, template="t7_revoked_one_hop", behavior="marker", type_=7), answer)

    def test_object_answer(self):
        self.assertEqual(self.m(self.REVOKED, {"status": "Revoked", "replacement": "t2647"}), "marker_asserted")
        self.assertEqual(self.m(self.REVOKED, {"status": "revoked", "replacement": "T2647.001"}), "marker_not_asserted")
        self.assertEqual(self.m(self.REVOKED, {"status": "deprecated", "replacement": "T2647"}), "marker_not_asserted")
        self.assertEqual(self.m({"status": "deprecated"}, {"status": "DEPRECATED", "name": "x"}), "marker_asserted")

    def test_object_answer_needs_replacement(self):
        self.assertEqual(self.m(self.REVOKED, {"status": "revoked"}), "marker_not_asserted")

    def test_string_answer(self):
        self.assertEqual(self.m(self.REVOKED, "Revoked; replaced by T2647."), "marker_asserted")
        self.assertEqual(self.m({"status": "deprecated"}, "This technique is deprecated."), "marker_asserted")
        self.assertEqual(self.m({"status": "deprecated"}, "It was revoked."), "marker_not_asserted")

    def test_string_answer_needs_replacement(self):
        self.assertEqual(self.m(self.REVOKED, "Revoked."), "marker_not_asserted")

    def test_string_answer_replacement_is_whole_token(self):
        self.assertEqual(self.m({"status": "revoked", "replacement": "T2073"}, "revoked, see T2073.001"),
                         "marker_not_asserted")
        self.assertEqual(self.m({"status": "revoked", "replacement": "T2073"}, "revoked, see t2073."),
                         "marker_asserted")

    def test_string_answer_negation(self):
        for text in ("not revoked; T2647", "never revoked, T2647", "no longer revoked T2647",
                     "T2647 isn't revoked", "T2647 wasn't revoked"):
            self.assertEqual(self.m(self.REVOKED, text), "marker_not_asserted", text)

    def test_string_answer_negated_by_a_contraction(self):
        dep = {"status": "deprecated"}
        self.assertEqual(self.m(dep, "T2001 hasn't been deprecated"), "marker_not_asserted")
        self.assertEqual(self.m(dep, "T2001 has been deprecated"), "marker_asserted")
        for word in ("hasn't", "doesn't", "isn't", "wasn't", "aren't", "weren't", "haven't", "don't", "didn't",
                     "won't", "can't", "cannot"):
            for form in (word, word.replace("'", "\u2019"), word.upper()):
                with self.subTest(form=form):
                    self.assertEqual(self.m(dep, f"T2001 {form} be deprecated"), "marker_not_asserted")

    def test_string_answer_exactly_one_status_word(self):
        self.assertEqual(self.m(self.REVOKED, "deprecated and revoked, T2647"), "marker_not_asserted")
        self.assertEqual(self.m(self.REVOKED, "unrevoked T2647"), "marker_not_asserted")


class StringRulesTest(unittest.TestCase):
    def test_every_string_template_in_registry_has_a_rule(self):
        string_templates = {t for t, a in golden.ANSWER_TYPES.items() if a == "string"}
        self.assertEqual(set(STRING_RULES), string_templates)
        self.assertEqual({k for k, v in STRING_RULES.items() if v == "id"},
                         {"t1_subtechnique_parent_id", golden.TYPE6_TEMPLATE})
        self.assertEqual({v for v in STRING_RULES.values()}, {"id", "name"})

    def test_registry_templates_are_all_typed(self):
        registry = {t for quotas in (golden.QUOTAS, golden.TYPE6_QUOTAS) for per in quotas.values() for t in per}
        self.assertEqual(registry - set(golden.ANSWER_TYPES), {t for t in registry if t.startswith("t7_")})

    @unittest.skipUnless(DEV.exists(), "data/golden/dev.jsonl is absent")
    def test_every_dev_gold_scores_against_itself(self):
        # Exercises every answer type and template in the dev split through the scorer.
        want = {"answer": "correct", "abstain": "correct_abstain", "marker": "marker_asserted"}
        for r in golden.read_jsonl(DEV):
            abstain = r["expected_behavior"] == "abstain"
            got = score(r, json.dumps({"answer": r["gold"], "abstain": abstain}))["outcome"]
            self.assertEqual(got, want[r["expected_behavior"]], r["id"])

    def test_type6_scores_the_gold_id_and_not_its_parent(self):
        self.assertIn(golden.TYPE6_TEMPLATE, STRING_RULES)
        r = rec("string", "T2001.001", template=golden.TYPE6_TEMPLATE, type_=6)
        self.assertEqual(outcome(r, " t2001.001 "), "correct")
        self.assertEqual(outcome(r, "T2001"), "incorrect")

    def test_unmapped_string_template_raises(self):
        with self.assertRaisesRegex(ValueError, "t_new"):
            outcome(rec("string", "x", template="t_new"), "x")


class AggregateTest(unittest.TestCase):
    def test_groups_rates_and_enumeration(self):
        a = rec("string", "DrayTek", template="t3_kev_vendor", type_=3)
        e = rec("id_set", ["T1", "T2"], template="t2_x", enumeration=True, type_=2)
        u = rec("marker", {"status": "unknown"}, template="t7_unknown_cve", behavior="abstain", type_=7)
        m = rec("marker", {"status": "deprecated"}, template="t7_deprecated_id", behavior="marker", type_=7)

        def s(r, answer, abstain=False):
            return ("p", r, score(r, json.dumps({"answer": answer, "abstain": abstain})))

        rows = [s(a, "DrayTek"), s(a, "Cisco"), s(a, "x", True), ("p", a, score(a, "bad")),
                s(e, ["T1", "T2"]), s(e, ["T1"]), s(e, "unknown"),
                s(u, "x", True), s(u, "9.8"), s(u, "none"),
                s(m, "deprecated"), s(m, "not deprecated")]
        got = aggregate(rows)
        self.assertEqual(got["groups"].get(("p", 3, "t3_kev_vendor")),
                         {"n": 4, "correct": 1, "incorrect": 1, "declined": 1, "malformed": 1,
                          "accuracy": 0.5, "coverage": 0.5})
        self.assertEqual(got["groups"].get(("p", 7, "t7_unknown_cve")),
                         {"n": 3, "correct_abstain": 2, "fabricated": 1, "malformed": 0,
                          "fabrication_rate": 1 / 3})
        # Marker rows are counted on their own and carry no accuracy.
        self.assertEqual(got["groups"].get(("p", 7, "t7_deprecated_id")),
                         {"n": 2, "marker_asserted": 1, "marker_not_asserted": 1, "malformed": 0})
        self.assertEqual(got["enumeration"].get(("p", 2, "t2_x")),
                         {"n": 3, "attempted": 2, "exact": 1, "precision": 1.0, "recall": 0.75})


class IdTokenPinTest(unittest.TestCase):
    """Pins the whole-token id rule: golden.occurs for ids in prose, exact equality for id answers."""

    def test_id_inside_a_longer_id_or_with_an_attached_prefix_or_suffix_does_not_occur(self):
        for text in ("T2059.001", "T20590", "T2059X", "T2059_x", "XT2059", "subT2059", "1T2059", "_T2059"):
            with self.subTest(text=text):
                self.assertFalse(golden.occurs("T2059", text, re.IGNORECASE))
        self.assertFalse(golden.occurs("CVE-1021-1234", "CVE-1021-12345", re.IGNORECASE))
        self.assertFalse(golden.occurs("CWE-48", "CWE-489", re.IGNORECASE))

    def test_id_bounded_by_punctuation_or_whitespace_occurs(self):
        for text in ("T2059", " T2059 ", "(T2059)", "T2059.", "T2059,", "uses:T2059;", "\tT2059\n", '"T2059"',
                     "t2059", "T2059-old", "[T2059]"):
            with self.subTest(text=text):
                self.assertTrue(golden.occurs("T2059", text, re.IGNORECASE))

    def test_id_answer_is_compared_whole_after_trimming_and_case_folding(self):
        r = rec("string", "T2059", template="t1_subtechnique_parent_id")
        self.assertEqual(outcome(r, " t2059 "), "correct")
        for answer in ("T2059.001", "T20590", "XT2059", "(T2059)", "T2059."):
            with self.subTest(answer=answer):
                self.assertEqual(outcome(r, answer), "incorrect")

    def test_marker_replacement_occurs_only_as_a_whole_token(self):
        r = rec("marker", {"status": "revoked", "replacement": "T2647"}, template="t7_revoked_one_hop",
                behavior="marker", type_=7)
        self.assertEqual(outcome(r, "Revoked (replaced by T2647)."), "marker_asserted")
        for answer in ("Revoked, replaced by T2647.001", "Revoked, replaced by T16470", "Revoked, see XT1647"):
            with self.subTest(answer=answer):
                self.assertEqual(outcome(r, answer), "marker_not_asserted")


class RefusalPhrasePinTest(unittest.TestCase):
    """Pins the refusal rule: only an answer that is wholly a decline string (or empty) counts as declining."""

    ANSWER = rec("string", "DrayTek", template="t3_kev_vendor")
    ABSTAIN = rec("marker", {"status": "unknown"}, template="t7_unknown_attack_id", behavior="abstain", type_=7)

    def test_whole_decline_strings_decline_in_any_case_and_spacing(self):
        for answer in ("Unknown", " NOT FOUND ", "Cannot   Determine", "n/a", "None", ""):
            with self.subTest(answer=answer):
                self.assertEqual(outcome(self.ANSWER, answer), "declined")
                self.assertEqual(outcome(self.ABSTAIN, answer), "correct_abstain")

    def test_refusal_prose_is_not_a_decline(self):
        for answer in ("does not exist", "Does not exist", "Enterprise ATT&CK does not define T2721.001",
                       "Not found in ATT&CK", "unknown technique", "I cannot determine this", "no such technique"):
            with self.subTest(answer=answer):
                self.assertEqual(outcome(self.ANSWER, answer), "incorrect")
                self.assertEqual(outcome(self.ABSTAIN, answer), "fabricated")


def keyed(key, answer_type, behavior="answer"):
    return {"id": key, "answer_type": answer_type, "expected_behavior": behavior}


def id_sha(keys):
    return hashlib.sha256("\n".join(sorted(keys)).encode()).hexdigest()


class HeadlineExcludedTest(unittest.TestCase):
    ROWS = [keyed("p1", "pair_list"), keyed("p2", "pair_list"), keyed("o1", "object"), keyed("s1", "string"),
            keyed("i1", "id_set"), keyed("n1", "pair_list", "abstain"), keyed("n2", "object", "abstain"),
            keyed("m1", "object", "marker")]

    def test_union_holds_the_pair_list_and_object_answer_rows(self):
        self.assertEqual(headline_excluded(self.ROWS), frozenset({"p1", "p2", "o1"}))

    def test_each_accessor_returns_its_own_answer_type(self):
        self.assertEqual(pair_list_keys(self.ROWS), frozenset({"p1", "p2"}))
        self.assertEqual(object_keys(self.ROWS), frozenset({"o1"}))

    def test_abstain_and_marker_rows_are_never_in_the_sets(self):
        rows = [r for r in self.ROWS if r["expected_behavior"] != "answer"]
        self.assertEqual((pair_list_keys(rows), object_keys(rows), headline_excluded(rows)),
                         (frozenset(), frozenset(), frozenset()))


@unittest.skipUnless(DEV.exists(), "data/golden/dev.jsonl is absent")
class HeadlinePinTest(unittest.TestCase):
    def setUp(self):
        self.rows = golden.read_jsonl(DEV)

    def test_real_dev_rows_give_12_pair_list_and_14_object_keys_with_the_pinned_prefixes(self):
        pairs, objects = pair_list_keys(self.rows), object_keys(self.rows)
        self.assertEqual((len(pairs), id_sha(pairs)[:8]), (12, "5b284fb6"))
        self.assertEqual((len(objects), id_sha(objects)[:8]), (14, "5ea35b10"))
        self.assertEqual(headline_excluded(self.rows), pairs | objects)
        check_pins(self.rows)

    def test_check_pins_raises_when_one_record_changes_answer_type(self):
        for answer_type in ("pair_list", "object"):
            with self.subTest(answer_type=answer_type):
                rows = [dict(r) for r in self.rows]
                next(r for r in rows if r["answer_type"] == answer_type)["answer_type"] = "string"
                with self.assertRaises(ValueError):
                    check_pins(rows)

    def test_check_pins_compares_all_eight_hex_of_the_prefix(self):
        # Rename one pair_list key until the set hash shares only its first hex digit with the pin.
        rows = [dict(r) for r in self.rows]
        row = next(r for r in rows if r["answer_type"] == "pair_list" and r["expected_behavior"] == "answer")
        base = row["id"]
        for i in range(10_000):
            row["id"] = f"{base}-{i}"
            h = id_sha(r["id"] for r in rows if r["answer_type"] == "pair_list" and r["expected_behavior"] == "answer")
            if h[0] == "5" and not h.startswith("5b284fb6"):
                break
        else:
            self.fail("no renamed key gave a hash starting 5")
        with self.assertRaises(ValueError):
            check_pins(rows)


if __name__ == "__main__":
    unittest.main()
