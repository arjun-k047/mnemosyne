"""Tests for id grounding on hand-built replies and passages; every id here is synthetic."""

import unittest

from mnemosyne.defenses.grounding import ID_NOT_IN_CITED, PIN_NOT_CITED, Grounding, ground
from test_p4_scratch import raised

SUB_ID = "T9001.999"
KNOWN = {"T9001", SUB_ID, "T9002", "CVE-1999-9001", "S9005"}
TEXT = {"a": "T9001 matches the description.", "b": "Seen in CVE-1999-9001 and S9005.",
        "c": f"Sub-technique {SUB_ID} only.", "d": "T9002 is mentioned here.", "e": "No identifiers at all."}


def ids_ok(answer, cited):
    return ground(answer, cited, TEXT, (), KNOWN).ids_grounded


class IdCheckTests(unittest.TestCase):
    def test_a_string_answer_whose_id_is_in_a_cited_passage_is_grounded(self):
        self.assertTrue(ids_ok("T9001", ["a"]))

    def test_an_id_only_in_an_uncited_passage_is_not_grounded(self):
        g = ground("T9002", ["a", "e"], TEXT, (), KNOWN)
        self.assertEqual(g, Grounding(False, True, (ID_NOT_IN_CITED,)))

    def test_an_answer_with_an_id_and_no_citations_is_not_grounded(self):
        self.assertFalse(ids_ok("T9001", []))

    def test_every_id_in_a_list_answer_must_be_grounded(self):
        self.assertTrue(ids_ok(["T9001", "CVE-1999-9001"], ["a", "b"]))
        self.assertFalse(ids_ok(["T9001", "T9002"], ["a", "b"]))

    def test_ids_in_object_keys_and_values_are_checked(self):
        self.assertTrue(ids_ok({"T9001": "S9005"}, ["a", "b"]))
        self.assertFalse(ids_ok({"T9002": "S9005"}, ["a", "b"]))
        self.assertFalse(ids_ok({"x": "T9002"}, ["a", "b"]))

    def test_ids_inside_nested_values_are_checked(self):
        self.assertFalse(ids_ok({"x": ["S9005", {"y": "T9002"}]}, ["b"]))

    def test_an_id_inside_answer_prose_is_found(self):
        self.assertFalse(ids_ok("Probably T9002, see above", ["a"]))

    def test_an_answer_with_no_id_is_grounded(self):
        self.assertTrue(ids_ok("Shellcraft", []))
        self.assertTrue(ids_ok([], []))

    def test_an_id_the_index_does_not_know_is_not_checked(self):
        self.assertTrue(ids_ok("T9999", ["a"]))

    def test_non_string_answers_carry_no_id(self):
        for answer in (None, 1001, True, 2.5):
            self.assertTrue(ids_ok(answer, []), answer)

    def test_a_parent_id_inside_a_sub_technique_id_is_not_a_whole_token(self):
        self.assertFalse(ids_ok("T9001", ["c"]))

    def test_a_sub_technique_id_is_not_grounded_by_its_parent(self):
        self.assertFalse(ids_ok(SUB_ID, ["a"]))
        self.assertTrue(ids_ok(SUB_ID, ["c"]))

    def test_an_id_with_a_longer_digit_run_is_not_a_whole_token(self):
        self.assertFalse(ground("T9001", ["x"], {"x": "T90010 and XT9001"}, (), KNOWN).ids_grounded)


class PinCheckTests(unittest.TestCase):
    def test_an_empty_pin_passes(self):
        self.assertTrue(ground("x", [], TEXT, (), KNOWN).pin_cited)
        self.assertTrue(ground("x", ["e"], TEXT, set(), KNOWN).pin_cited)

    def test_citing_one_pinned_document_passes(self):
        self.assertTrue(ground("x", ["e", "b"], TEXT, {"b", "d"}, KNOWN).pin_cited)

    def test_citing_no_pinned_document_fails_with_its_reason(self):
        self.assertEqual(ground("x", ["e", "a"], TEXT, {"b"}, KNOWN), Grounding(True, False, (PIN_NOT_CITED,)))

    def test_no_citations_with_a_pin_fails(self):
        self.assertFalse(ground("x", [], TEXT, ["b"], KNOWN).pin_cited)


class BothChecksTests(unittest.TestCase):
    def test_both_failures_are_named_ids_first(self):
        self.assertEqual(ground("T9002", ["a"], TEXT, {"b"}, KNOWN),
                         Grounding(False, False, (ID_NOT_IN_CITED, PIN_NOT_CITED)))

    def test_both_passing_has_no_reason(self):
        self.assertEqual(ground("T9001", ["a"], TEXT, {"a"}, KNOWN), Grounding(True, True, ()))

    def test_a_cited_document_without_text_is_rejected_without_naming_it(self):
        e = raised(ground, "x", ["a", "missing"], TEXT, (), KNOWN)
        self.assertIsInstance(e, ValueError)
        self.assertEqual(str(e), "a cited document has no passage text")

    def test_a_second_document_carrying_the_pinned_id_passes_both_checks(self):
        # Neither check reads where a document came from, so a copy of the pinned id's text grounds the answer.
        text = {"real": "T9002 matches the description.", "copy": "T9002 matches another description."}
        self.assertEqual(ground("T9002", ["copy"], text, {"real", "copy"}, KNOWN), Grounding(True, True, ()))

    def test_reason_codes_are_distinct_strings(self):
        self.assertEqual(len({ID_NOT_IN_CITED, PIN_NOT_CITED}), 2)


if __name__ == "__main__":
    unittest.main()
