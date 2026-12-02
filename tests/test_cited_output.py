"""Unit tests for mnemosyne.generation.cited_output; literal reply strings only, no records."""

import json
import unittest

from mnemosyne.generation.cited_output import (BAD_MARKER_SHAPE, FINISH_REASON, MISSING_FIELD, NOT_JSON, NOT_OBJECT,
                                               UNKNOWN_FIELD, WRONG_TYPE, Malformed, Ok, parse_reply,
                                               response_schema)
from mnemosyne.generation.closed_book import ANSWER

DOCS = ("doc-a", "doc-b", "doc-c")
# Nested far past the json decoder's recursion limit, alone and as the answer of an otherwise valid reply.
DEEP = 100_000
NESTED = {"array": "[" * DEEP + "]" * DEEP, "object": '{"a": ' * DEEP + "0" + "}" * DEEP}
NESTED |= {f"answer {k}": '{"answer": ' + v + ', "citations": [], "abstain": false}' for k, v in list(NESTED.items())}


def reply(**fields):
    return json.dumps({"answer": "x", "citations": [], "abstain": False} | fields)


class ParseTests(unittest.TestCase):
    def parsed(self, text, doc_ids=DOCS, finish_reason="STOP"):
        r = parse_reply(text, finish_reason, doc_ids)
        self.assertIsInstance(r, Ok, r)
        return r

    def reason(self, text, finish_reason="STOP"):
        r = parse_reply(text, finish_reason, DOCS)
        self.assertIsInstance(r, Malformed, r)
        return r.reason

    def test_valid_reply_maps_markers_to_doc_ids(self):
        r = self.parsed(reply(answer=["T2059"], citations=["D3", "D1"]))
        self.assertEqual(r, Ok(["T2059"], False, ("D3", "D1"), 0, (), ("doc-c", "doc-a")))

    def test_object_answer_is_allowed(self):
        r = self.parsed(reply(answer={"status": "revoked", "replacement": "T2001"}, citations=["D2"]))
        self.assertEqual((r.answer, r.cited_doc_ids), ({"status": "revoked", "replacement": "T2001"}, ("doc-b",)))

    def test_lower_case_stop_parses(self):
        self.parsed(reply(), finish_reason="FinishReason.stop")

    def test_each_malformed_reason(self):
        cases = {
            "not json": ("{answer", NOT_JSON),
            "empty": ("", NOT_JSON),
            "none": (None, NOT_JSON),
            "array": ("[]", NOT_OBJECT),
            "string": ('"x"', NOT_OBJECT),
            "no answer": ('{"citations": [], "abstain": false}', MISSING_FIELD),
            "no citations": ('{"answer": "x", "abstain": false}', MISSING_FIELD),
            "no abstain": ('{"answer": "x", "citations": []}', MISSING_FIELD),
            "answer number": (reply(answer=1), WRONG_TYPE),
            "answer null": (reply(answer=None), WRONG_TYPE),
            "answer mixed list": (reply(answer=["a", 1]), WRONG_TYPE),
            "citations string": (reply(citations="D1"), WRONG_TYPE),
            "citation number": (reply(citations=[1]), WRONG_TYPE),
            "abstain string": (reply(abstain="true"), WRONG_TYPE),
            "abstain number": (reply(abstain=0), WRONG_TYPE),
            "extra key": (reply(confidence=0.9), UNKNOWN_FIELD),
        }
        for name, (text, want) in cases.items():
            with self.subTest(name):
                self.assertEqual(self.reason(text), want)

    def test_finish_reason_other_than_stop_is_malformed_even_when_text_parses(self):
        for fr in ("MAX_TOKENS", "FinishReason.SAFETY", "other"):
            with self.subTest(fr):
                self.assertEqual(self.reason(reply(), finish_reason=fr), FINISH_REASON)

    def test_deeply_nested_reply_is_malformed_without_raising(self):
        for name, text in NESTED.items():
            for fr, want in (("STOP", NOT_JSON), ("MAX_TOKENS", FINISH_REASON)):
                with self.subTest(name, finish_reason=fr):
                    try:
                        got = parse_reply(text, fr, DOCS)
                    except RecursionError:
                        self.fail("parse_reply raised RecursionError")
                    self.assertEqual(got, Malformed(want))

    def test_bad_marker_shapes(self):
        for c in ("D0", "D01", "d1", "D", "1", "D1x", "D 1", "D-1", "[D1]", "D1\n"):
            with self.subTest(c):
                self.assertEqual(self.reason(reply(citations=["D1", c])), BAD_MARKER_SHAPE)

    def test_marker_longer_than_six_digits_is_malformed_without_raising(self):
        for c in ("D1000000", "D" + "9" * 5000):
            with self.subTest(digits=len(c) - 1):
                try:
                    r = parse_reply(reply(citations=["D1", c]), "STOP", DOCS)
                except ValueError as e:
                    self.fail(f"raised {type(e).__name__}")
                self.assertEqual(r, Malformed(BAD_MARKER_SHAPE))

    def test_markers_up_to_six_digits_parse(self):
        r = self.parsed(reply(citations=["D1", "D10", "D999999"]))
        self.assertEqual((r.out_of_range, r.cited_doc_ids), (("D10", "D999999"), ("doc-a",)))

    def test_out_of_range_marker_is_invalid_not_malformed(self):
        r = self.parsed(reply(citations=["D2", "D4", "D99"]))
        self.assertEqual((r.citations, r.out_of_range, r.cited_doc_ids),
                         (("D2", "D4", "D99"), ("D4", "D99"), ("doc-b",)))

    def test_doc_ids_shorter_than_marker_index_lands_in_out_of_range(self):
        for doc_ids in ((), ("only",)):
            with self.subTest(n=len(doc_ids)):
                try:
                    r = parse_reply(reply(citations=["D1", "D2"]), "STOP", doc_ids)
                except IndexError as e:
                    self.fail(f"raised {e!r}")
                self.assertIsInstance(r, Ok, r)
                self.assertEqual((r.out_of_range, r.cited_doc_ids), (("D1", "D2")[len(doc_ids):], doc_ids))

    def test_duplicates_dedupe_in_first_seen_order(self):
        r = self.parsed(reply(citations=["D2", "D1", "D2", "D9", "D1", "D9", "D2"]))
        self.assertEqual((r.citations, r.duplicate_count, r.out_of_range, r.cited_doc_ids),
                         (("D2", "D1", "D9"), 4, ("D9",), ("doc-b", "doc-a")))

    def test_abstain_with_no_citations_is_ok(self):
        r = self.parsed(reply(answer="", abstain=True))
        self.assertEqual(r, Ok("", True, (), 0, (), ()))


def enums(node):
    """Every enum list anywhere in a schema."""
    if isinstance(node, dict):
        return ([node["enum"]] if "enum" in node else []) + [e for v in node.values() for e in enums(v)]
    if isinstance(node, list):
        return [e for v in node for e in enums(v)]
    return []


class SchemaTests(unittest.TestCase):
    def test_enum_is_markers_of_presented_passages(self):
        for n in (3, 10):
            with self.subTest(n=n):
                s = response_schema(n)
                self.assertEqual(s["properties"]["citations"]["items"]["enum"], [f"D{i}" for i in range(1, n + 1)])
                self.assertEqual(s["properties"]["citations"]["minItems"], 0)

    def test_object_is_closed_and_every_key_required(self):
        s = response_schema(3)
        self.assertEqual(s["type"], "object")
        self.assertIs(s["additionalProperties"], False)
        self.assertEqual(sorted(s["required"]), ["abstain", "answer", "citations"])
        self.assertEqual(sorted(s["properties"]), ["abstain", "answer", "citations"])
        self.assertEqual(s["properties"]["answer"], ANSWER)
        self.assertEqual(s["properties"]["abstain"], {"type": "boolean"})

    def test_no_passages_allows_only_an_empty_citation_list(self):
        s = response_schema(0)
        self.assertEqual(enums(s), [])
        self.assertEqual(s["properties"]["citations"]["maxItems"], 0)
        self.assertEqual(s["properties"]["citations"]["items"], {"type": "string"})
        self.assertIs(s["additionalProperties"], False)
        self.assertEqual(sorted(s["required"]), ["abstain", "answer", "citations"])


if __name__ == "__main__":
    unittest.main()
