"""Tests for id candidate extraction and validation."""

import unittest
from pathlib import Path

import synthetic
from mnemosyne.eval.retrieval_run import load
from mnemosyne.ingest.extract import candidate_ids, extract_ids
from mnemosyne.ingest.ids import IdTable

REPO = Path(__file__).resolve().parents[1]

KEV_IDS = {"CVE-1024-0001", "CVE-1024-0002"}
CWE_IDS = {"CWE-48", "CWE-59"}


class ExtractTests(unittest.TestCase):
    def setUp(self):
        self.table = IdTable.from_bundle(synthetic.bundle())

    def extract(self, text):
        return extract_ids(text, self.table, KEV_IDS, CWE_IDS)

    def test_valid_ids_of_each_kind(self):
        text = ("T2001 and T2001.001 seen with G3001 using S1001, M1001, TA1001, C1001, DC0001, DET0001, "
                "AN3001; CVE-1024-0002 is CWE-48.")
        self.assertEqual(self.extract(text), ["AN3001", "C1001", "CVE-1024-0002", "CWE-48", "DC0001", "DET0001",
                                              "G3001", "M1001", "S1001", "T2001", "T2001.001", "TA1001"])

    def test_revoked_and_deprecated_ids_are_still_known_ids(self):
        self.assertEqual(self.extract("T2005 T2006"), ["T2005", "T2006"])

    def test_shape_alikes_are_rejected(self):
        self.assertEqual(self.extract("G3234 M2020 C2000 TA2000 T9999 DS0001"), [])

    def test_cve_and_cwe_outside_the_sets_are_rejected(self):
        self.assertEqual(self.extract("CVE-1099-0001 CWE-1"), [])

    def test_malformed_subtechnique_suffix_returns_nothing(self):
        self.assertEqual(self.extract("T2001.1 and T2001.0011 and T2001.00"), [])

    def test_subtechnique_url_path_does_not_yield_its_parent(self):
        self.assertEqual(self.extract("https://attack.mitre.org/techniques/T2001/001"), [])
        self.assertEqual(self.extract("https://attack.mitre.org/techniques/T2001"), ["T2001"])

    def test_non_technique_id_followed_by_slash_digit_is_kept(self):
        self.assertEqual(self.extract("CWE-48/89, CVE-1024-0001/2 and G3001/2"), ["CVE-1024-0001", "CWE-48", "G3001"])

    def test_sentence_final_period_is_not_a_suffix(self):
        self.assertEqual(self.extract("It used T2001."), ["T2001"])

    def test_lowercase_is_not_matched(self):
        self.assertEqual(self.extract("t2001 g3001 cve-1024-0001 cwe-48"), [])

    def test_embedded_in_word_is_not_matched(self):
        self.assertEqual(self.extract("XT1001 T2001X"), [])

    def test_duplicates_collapse(self):
        self.assertEqual(self.extract("T2001, T2001"), ["T2001"])


class KnowsEverything:
    """An id table and id sets that accept every candidate, so extract_ids returns every unskipped candidate."""

    def lookup(self, _):
        return {"status": "known"}

    def __contains__(self, _):
        return True


class CandidateIdsTests(unittest.TestCase):
    def test_each_id_kind(self):
        self.assertEqual(candidate_ids("T2001 then T2001.001, CVE-1024-0002 and CWE-48."),
                         ["T2001", "T2001.001", "CVE-1024-0002", "CWE-48"])

    def test_malformed_tail_is_rejected(self):
        self.assertEqual(candidate_ids("T2001.1 and T2001.0011 and T2001.00"), [])

    def test_subtechnique_url_path_does_not_yield_its_parent(self):
        self.assertEqual(candidate_ids("https://attack.mitre.org/techniques/T2001/001"), [])
        self.assertEqual(candidate_ids("CWE-48/89"), ["CWE-48"])

    def test_unknown_ids_are_still_candidates(self):
        self.assertEqual(candidate_ids("T9999 CVE-1099-0001 CWE-1"), ["T9999", "CVE-1099-0001", "CWE-1"])

    def test_duplicates_removed_in_order_of_first_appearance(self):
        self.assertEqual(candidate_ids("CWE-59, T2001, CWE-59 and T2001 again, then CVE-1024-0001"),
                         ["CWE-59", "T2001", "CVE-1024-0001"])

    def test_lowercase_is_not_matched(self):
        self.assertEqual(candidate_ids("t2001 cve-1024-0001 cwe-48"), [])

    @unittest.skipUnless((REPO / "data/index/documents.jsonl").exists(), "data/index is absent")
    def test_covers_extract_ids_on_every_dev_query(self):
        rows, _, _ = load()
        everything = KnowsEverything()
        missed = sum(not set(extract_ids(r["query"], everything, everything, everything))
                     <= set(candidate_ids(r["query"])) for r in rows)
        self.assertGreater(len(rows), 0)
        self.assertEqual(missed, 0)
