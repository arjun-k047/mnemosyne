"""Tests for input verification and the document and relationship builder."""

import hashlib
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import synthetic
from mnemosyne.ingest.documents import ATTACK_PATH, KEV_PATH, build, load_inputs, verify_inputs, write_jsonl

ROOT = Path(__file__).resolve().parents[1]


def by_doc_id(docs):
    return {d["doc_id"]: d for d in docs}


class VerifyInputsTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.tmp)
        (self.tmp / "a.json").write_bytes(b"{}")
        (self.tmp / "nvd").mkdir()
        (self.tmp / "nvd" / "page_0000.json").write_bytes(b"[]")
        for path in (ATTACK_PATH, KEV_PATH):
            (self.tmp / path).parent.mkdir(parents=True)
            (self.tmp / path).write_bytes(b"{}")
        sha = lambda b: hashlib.sha256(b).hexdigest()
        self.manifest = {"sources": [
            {"name": "a", "path": "a.json", "sha256": sha(b"{}")},
            {"name": "attack", "path": ATTACK_PATH, "sha256": sha(b"{}")},
            {"name": "kev", "path": KEV_PATH, "sha256": sha(b"{}")},
            {"name": "nvd", "path": "nvd/", "pages": [{"file": "page_0000.json", "sha256": sha(b"[]")}]},
        ]}

    def test_all_match_returns_each_path_and_hash(self):
        got = verify_inputs(self.manifest, self.tmp)
        self.assertEqual(sorted(got), sorted(["a.json", ATTACK_PATH, KEV_PATH, "nvd/page_0000.json"]))

    def test_mismatch_raises(self):
        (self.tmp / "nvd" / "page_0000.json").write_bytes(b"[1]")
        with self.assertRaisesRegex(ValueError, "nvd/page_0000.json"):
            verify_inputs(self.manifest, self.tmp)

    def test_attack_mismatch_raises(self):
        (self.tmp / ATTACK_PATH).write_bytes(b"[]")
        with self.assertRaisesRegex(ValueError, ATTACK_PATH):
            verify_inputs(self.manifest, self.tmp)

    def test_kev_mismatch_raises(self):
        (self.tmp / KEV_PATH).write_bytes(b"[]")
        with self.assertRaisesRegex(ValueError, KEV_PATH):
            verify_inputs(self.manifest, self.tmp)

    def test_page_missing_from_manifest_raises(self):
        # load_inputs reads every page_*.json, so a page the manifest does not list would go unverified.
        (self.tmp / "nvd" / "page_0001.json").write_bytes(b"[]")
        with self.assertRaisesRegex(ValueError, "nvd/page_0001.json"):
            verify_inputs(self.manifest, self.tmp)


class BuildTests(unittest.TestCase):
    def setUp(self):
        self.docs, self.rels = build(synthetic.bundle(), synthetic.kev(), synthetic.nvd())
        self.d = by_doc_id(self.docs)

    def test_one_document_per_live_object_of_each_type(self):
        self.assertEqual(Counter(d["type"] for d in self.docs), Counter({
            "technique": 2, "sub-technique": 1, "mitigation": 1, "group": 1, "software": 2, "campaign": 1,
            "tactic": 2, "analytic": 1, "kev": 2, "nvd": 2}))

    def test_detection_strategies_data_components_and_deprecated_objects_are_not_documents(self):
        for doc_id in ("detection-strategy:DET0001", "data-component:DC0001", "technique:T2006", "group:G3002",
                       "mitigation:T2002"):
            self.assertNotIn(doc_id, self.d)
        self.assertNotIn("DET0001", {d["id"] for d in self.docs})

    def test_technique_carries_tactic_names_from_tactic_objects(self):
        t = self.d["technique:T2001"]
        self.assertEqual(t["tactics"], ["Opening Move", "Low Profile"])
        self.assertIn("Low Profile", t["text"])
        self.assertEqual(self.d["sub-technique:T2001.001"]["parent"], "T2001")

    def test_sub_technique_text_names_its_parent(self):
        self.assertEqual(self.d["sub-technique:T2001.001"]["text"],
                         "T2001.001 Name T2001.001\nSub-technique of: T2001 Name T2001\nTactics: Opening Move\n"
                         "Platforms: Windows\nDescription of T2001.001.")

    def test_software_type(self):
        self.assertEqual(self.d["software:S1001"]["software_type"], "malware")
        self.assertEqual(self.d["software:S1002"]["software_type"], "tool")

    def test_analytic_links_and_resolved_data_component_names(self):
        a = self.d["analytic:AN3001"]
        self.assertEqual((a["detection_strategy"], a["technique_ids"]), ("DET0001", ["T2001"]))
        self.assertEqual(a["data_components"], ["Process Creation"])
        self.assertIn("Process Creation", a["text"])

    def test_analytic_text(self):
        self.assertEqual(self.d["analytic:AN3001"]["text"],
                         "AN3001 Name AN3001\nDetection strategy: DET0001 Name DET0001\nTechniques: T2001\n"
                         "Platforms: Windows\nData components: Process Creation\nDescription of AN3001.\n"
                         "Log source: Process Creation / WinEventLog:Security / EventCode=4688")

    def test_analytic_link_status(self):
        b = synthetic.bundle()
        an2 = synthetic.obj("x-mitre-analytic", "AN3002", "an2")
        an3 = synthetic.obj("x-mitre-analytic", "AN3003", "an3")
        det2 = synthetic.obj("x-mitre-detection-strategy", "DET0002", "det2", deprecated=True,
                             x_mitre_analytic_refs=[an2["id"]])
        b["objects"] += [an2, an3, det2]
        d = by_doc_id(build(b, synthetic.kev(), synthetic.nvd())[0])
        self.assertEqual({k: d[f"analytic:{k}"].get("link_status") for k in ("AN3001", "AN3002", "AN3003")},
                         {"AN3001": "linked", "AN3002": "strategy_deprecated", "AN3003": "unreferenced"})
        self.assertEqual(d["analytic:AN3002"]["text"], "AN3002 Name AN3002\nDescription of AN3002.")

    def test_missing_data_component_reference_raises_naming_it(self):
        b = synthetic.bundle()
        an = next(o for o in b["objects"] if o["type"] == "x-mitre-analytic")
        an["x_mitre_log_source_references"][0]["x_mitre_data_component_ref"] = "x-mitre-data-component--missing"
        with self.assertRaises(Exception) as cm:
            build(b, synthetic.kev(), synthetic.nvd())
        self.assertIsInstance(cm.exception, ValueError)
        self.assertIn("x-mitre-data-component--missing", str(cm.exception))
        self.assertIn("AN3001", str(cm.exception))

    def test_nvd_record_without_english_description_raises_naming_it(self):
        nvd = synthetic.nvd()
        nvd[0]["cve"]["descriptions"] = [{"lang": "es", "value": "Hola."}]
        with self.assertRaises(Exception) as cm:
            build(synthetic.bundle(), synthetic.kev(), nvd)
        self.assertIsInstance(cm.exception, ValueError)
        self.assertIn("CVE-1024-0001", str(cm.exception))

    def test_campaign_dates_missing_are_not_written_as_none(self):
        b = synthetic.bundle()
        camp = next(o for o in b["objects"] if o["type"] == "campaign")
        for drop, line in ((("first_seen", "last_seen"), None),
                           (("last_seen",), "Active: 2024-01-01T00:00:00Z to unknown")):
            with self.subTest(drop=drop):
                c = {k: v for k, v in camp.items() if k not in drop}
                b2 = {**b, "objects": [c if o is camp else o for o in b["objects"]]}
                text = by_doc_id(build(b2, synthetic.kev(), synthetic.nvd())[0])["campaign:C1001"]["text"]
                self.assertNotIn("None", text)
                self.assertEqual(next((x for x in text.split("\n") if x.startswith("Active:")), None), line)

    def test_link_to_non_live_tactic_or_parent_raises_naming_it(self):
        for ext, missing in (("TA1005", "stealth"), ("T2001", "T2001")):
            with self.subTest(deprecated=ext):
                b = synthetic.bundle()
                o = next(o for o in b["objects"] if o["type"] in ("x-mitre-tactic", "attack-pattern")
                         and o["external_references"][0]["external_id"] == ext)
                o["x_mitre_deprecated"] = True
                with self.assertRaises(Exception) as cm:
                    build(b, synthetic.kev(), synthetic.nvd())
                self.assertIsInstance(cm.exception, ValueError)
                self.assertIn(missing, str(cm.exception))

    def test_kev_text(self):
        self.assertEqual(self.d["kev:CVE-1024-0002"]["text"],
                         "CVE-1024-0002 Widget RCE\nVendor: Acme; product: Widget\nWidget allows RCE.\n"
                         "Weaknesses: CWE-48\nKnown ransomware campaign use: Known\nDate added: 2024-01-02\n"
                         "Required action: Patch.\nNotes: https://example.org/a")
        k = self.d["kev:CVE-1024-0001"]
        self.assertEqual(k["text"], "CVE-1024-0001 Gadget SQLi\nVendor: Acme; product: Gadget\nGadget SQLi.\n"
                                    "Known ransomware campaign use: Unknown\nDate added: 2024-01-01\n"
                                    "Required action: Patch.")
        self.assertEqual(k["due_date"], "2024-01-22")

    def test_nvd_text(self):
        self.assertEqual(self.d["nvd:CVE-1024-0001"]["text"],
                         "CVE-1024-0001\nGadget SQL injection.\nWeaknesses: CWE-59\n"
                         "CVSS 3.1: 9.8 CRITICAL CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H\n"
                         "Published: 2024-01-01T00:00:00.000")
        self.assertEqual(self.d["nvd:CVE-1023-9999"]["text"], "CVE-1023-9999\nOld bug.\nPublished: 2023-01-01T00:00:00.000")

    def test_kev_and_nvd_documents(self):
        k = self.d["kev:CVE-1024-0002"]
        self.assertEqual((k["id"], k["cwes"]), ("CVE-1024-0002", ["CWE-48"]))
        n = self.d["nvd:CVE-1024-0001"]
        self.assertEqual((n["description"], n["cwes"]), ("Gadget SQL injection.", ["CWE-59"]))
        self.assertEqual(n["cvss_v31"]["base_score"], 9.8)
        self.assertTrue(n["in_kev_snapshot"])
        self.assertFalse(self.d["nvd:CVE-1023-9999"]["in_kev_snapshot"])

    def test_documents_are_whole_source_text(self):
        self.assertIn("Description of T2001.", self.d["technique:T2001"]["text"])

    def test_relationships_only_among_live_objects(self):
        got = {(r["type"], r["source_id"], r["target_id"], r["description"]) for r in self.rels}
        self.assertEqual(got, {
            ("subtechnique-of", "T2001.001", "T2001", ""), ("mitigates", "M1001", "T2001", "Block it."),
            ("uses", "G3001", "T2001", "G3001 used it."), ("uses", "G3001", "S1001", ""),
            ("attributed-to", "C1001", "G3001", ""), ("detects", "DET0001", "T2001", "")})

    def test_output_is_sorted_and_byte_identical_across_builds(self):
        self.assertEqual([d["doc_id"] for d in self.docs], sorted(d["doc_id"] for d in self.docs))
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        write_jsonl(tmp / "a.jsonl", self.docs)
        docs2, _ = build(synthetic.bundle(), synthetic.kev(), synthetic.nvd())
        write_jsonl(tmp / "b.jsonl", docs2)
        self.assertEqual((tmp / "a.jsonl").read_bytes(), (tmp / "b.jsonl").read_bytes())
        first = json.loads((tmp / "a.jsonl").read_text().splitlines()[0])
        self.assertEqual(list(first), sorted(first))


INDEX = ROOT / "data" / "index"
EXPECTED_DOCS = {"technique": 227, "sub-technique": 479, "mitigation": 44, "group": 178, "software": 842,
                 "campaign": 57, "tactic": 15, "kev": 1656, "nvd": 1754, "analytic": 1770}


def read_jsonl(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@unittest.skipUnless((ROOT / "data" / "raw").exists() and INDEX.exists(), "data/raw or data/index is absent")
class IndexCountTests(unittest.TestCase):
    """Counts from a fresh build of data/raw and from the written data/index files must agree."""

    @classmethod
    def setUpClass(cls):
        cls.built_docs, cls.built_rels = build(*load_inputs(ROOT))
        cls.index_docs = read_jsonl(INDEX / "documents.jsonl")
        cls.index_rels = read_jsonl(INDEX / "relationships.jsonl")

    def test_counts_per_type(self):
        for docs in (self.built_docs, self.index_docs):
            self.assertEqual(dict(Counter(d["type"] for d in docs)), EXPECTED_DOCS)

    def test_document_total(self):
        self.assertEqual((len(self.built_docs), len(self.index_docs)), (7022, 7022))

    def test_relationship_total(self):
        self.assertEqual((len(self.built_rels), len(self.index_rels)), (21660, 21660))

    def test_analytic_link_status(self):
        expected = {"linked": 1755, "strategy_deprecated": 13, "unreferenced": 2}
        for docs in (self.built_docs, self.index_docs):
            self.assertEqual(dict(Counter(d["link_status"] for d in docs if d["type"] == "analytic")), expected)


@unittest.skipUnless((ROOT / "data" / "raw").exists() and INDEX.exists(), "data/raw or data/index is absent")
class DocumentsAuditTests(unittest.TestCase):
    def audit(self, index_dir):
        with tempfile.TemporaryDirectory() as tmp:
            detail = Path(tmp) / "audit.txt"
            run = subprocess.run([sys.executable, str(ROOT / "scripts/audit_documents.py"), str(detail),
                                  str(index_dir)], capture_output=True, text=True)
            self.assertNotIn("Traceback", run.stderr)
            return run, detail.read_text(encoding="utf-8")

    def test_analytic_techniques_line_is_checked(self):
        run, _ = self.audit(INDEX)
        self.assertRegex(run.stdout, r"\| 9 analytic techniques \| PASS \|")
        lines = (INDEX / "documents.jsonl").read_text(encoding="utf-8").splitlines(keepends=True)
        i = next(i for i, ln in enumerate(lines) if '"type": "analytic"' in ln and "Techniques: " in ln)
        doc = json.loads(lines[i])
        line = next(ln for ln in doc["text"].split("\n") if ln.startswith("Techniques: "))
        doc["text"] = doc["text"].replace(line, line + ", T9999")
        lines[i] = json.dumps(doc, ensure_ascii=False, sort_keys=True) + "\n"
        index = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, index)
        (index / "documents.jsonl").write_text("".join(lines), encoding="utf-8")
        (index / "relationships.jsonl").symlink_to(INDEX / "relationships.jsonl")
        run, detail = self.audit(index)
        self.assertEqual(run.returncode, 1)
        self.assertRegex(run.stdout, r"\| 9 analytic techniques \| FAIL \|")
        self.assertRegex(detail, rf"{doc['doc_id']} Techniques")
