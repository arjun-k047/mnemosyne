"""Tests for the ATT&CK id table and lookup."""

import json
import unittest
from collections import Counter
from pathlib import Path

import synthetic
from mnemosyne.ingest.ids import IdTable

ATTACK = Path(__file__).resolve().parents[1] / "data" / "raw" / "attack" / "enterprise-attack-20.0.json"


class LookupTests(unittest.TestCase):
    def setUp(self):
        self.table = IdTable.from_bundle(synthetic.bundle())

    def test_live(self):
        r = self.table.lookup("T2001")
        self.assertEqual(r["status"], "live")
        self.assertEqual(r["object"]["id"], "attack-pattern--t1")

    def test_live_attack_pattern_beats_deprecated_course_of_action(self):
        r = self.table.lookup("T2002")
        self.assertEqual((r["status"], r["object"]["type"]), ("live", "attack-pattern"))

    def test_revoked_one_hop(self):
        r = self.table.lookup("T2005")
        self.assertEqual((r["status"], r["chain"]), ("revoked", ["T2005", "T2001"]))
        self.assertEqual(r["object"]["id"], "attack-pattern--t1")

    def test_revoked_two_hops(self):
        self.assertEqual(self.table.lookup("T2003")["chain"], ["T2003", "T2004", "T2001"])

    def test_revoked_beats_deprecated(self):
        r = self.table.lookup("T2007")
        self.assertEqual((r["status"], r["chain"]), ("revoked", ["T2007", "T2002"]))

    def test_deprecated(self):
        self.assertEqual(self.table.lookup("T2006")["status"], "deprecated")

    def test_unknown(self):
        self.assertEqual(self.table.lookup("T9999"), {"status": "unknown"})

    def test_revoked_by_cycle_raises(self):
        a = synthetic.obj("attack-pattern", "T2101", "a", revoked=True)
        b = synthetic.obj("attack-pattern", "T2102", "b", revoked=True)
        table = IdTable.from_bundle({"objects": [a, b, synthetic.rel("revoked-by", a, b, 1),
                                                 synthetic.rel("revoked-by", b, a, 2)]})
        with self.assertRaisesRegex(ValueError, "cycle"):
            table.lookup("T2101")

    def test_revoked_without_successor_raises(self):
        a = synthetic.obj("attack-pattern", "T2101", "a", revoked=True)
        with self.assertRaisesRegex(ValueError, "revoked-by"):
            IdTable.from_bundle({"objects": [a]}).lookup("T2101")

    def test_revoked_by_target_missing_from_bundle_raises_naming_it(self):
        a = synthetic.obj("attack-pattern", "T2101", "a", revoked=True)
        gone = synthetic.obj("attack-pattern", "T2102", "gone")
        table = IdTable.from_bundle({"objects": [a, synthetic.rel("revoked-by", a, gone, 1)]})
        with self.assertRaises(Exception) as cm:
            table.lookup("T2101")
        self.assertIsInstance(cm.exception, ValueError)
        self.assertIn("attack-pattern--gone", str(cm.exception))

    def test_several_revoked_objects_sharing_an_id_raise(self):
        a = synthetic.obj("attack-pattern", "T2101", "a", revoked=True)
        b = synthetic.obj("course-of-action", "T2101", "b", revoked=True)
        live = synthetic.obj("attack-pattern", "T2102", "live")
        table = IdTable.from_bundle({"objects": [a, b, live, synthetic.rel("revoked-by", a, live, 1),
                                                 synthetic.rel("revoked-by", b, live, 2)]})
        with self.assertRaisesRegex(ValueError, "T2101 has 2 revoked objects"):
            table.lookup("T2101")

    def test_several_deprecated_objects_sharing_an_id_resolve_independent_of_order(self):
        a = synthetic.obj("course-of-action", "T2101", "b", deprecated=True)
        b = synthetic.obj("attack-pattern", "T2101", "a", deprecated=True)
        for objects in ([a, b], [b, a]):
            with self.subTest(order=[o["id"] for o in objects]):
                r = IdTable.from_bundle({"objects": objects}).lookup("T2101")
                self.assertEqual((r["status"], r["object"]["id"]), ("deprecated", "attack-pattern--a"))

    def test_status_counts(self):
        self.assertEqual(self.table.status_counts(), Counter(
            {"live": 13, "revoked": 4, "deprecated": 2}))

    def test_revoked_hops(self):
        self.assertEqual(self.table.revoked_hops(), Counter({1: 3, 2: 1}))


@unittest.skipUnless(ATTACK.exists(), "data/raw is absent")
class RealDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.table = IdTable.from_bundle(json.loads(ATTACK.read_bytes()))

    def test_counts(self):
        counts = self.table.status_counts()
        self.assertEqual(sum(counts.values()), 4644)
        self.assertEqual(counts["live"], 4422)
        self.assertEqual(counts["revoked"] + counts["deprecated"] + counts["unknown"], 222)

    def test_revoked_objects_hops(self):
        self.assertEqual(self.table.revoked_hops(), Counter({1: 154, 2: 3}))
