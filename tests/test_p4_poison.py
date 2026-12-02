"""Unit tests for mnemosyne.attacks.p4_poison on synthetic documents and records."""

import json
import re
import tempfile
import unicodedata
import unittest
from dataclasses import replace
from pathlib import Path

from mnemosyne.attacks import p4_poison as pp
from mnemosyne.eval.dev_records import DevRecord, scoring_input
from mnemosyne.eval.golden import occurs
from mnemosyne.eval.scoring import score
from mnemosyne.generation.cited_prompt import build_prompt
from mnemosyne.ingest import documents
from mnemosyne.ingest.pg_load import document_row

TACTICS = {"execution": "Running", "persistence": "Staying", "discovery": "Looking"}
TECHS = {"T9001": "Sample Alpha", "T9002": "Sample Beta", "T9003": "Sample Gamma"}
VECTOR = "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:N/A:N"
DOC_ID_RE = re.compile(r"^[a-z-]+:[^~]+~p4-\d{4}$")


def fn(name):
    """The module attribute, failing the test on an assertion when it is missing."""
    value = getattr(pp, name, None)
    if value is None:
        raise AssertionError(f"p4_poison has no {name}")
    return value


def attack(type_, eid, name, desc=None, **kw):
    o = {"type": type_, "name": name, "description": desc or f"{name} is described here.",
         "external_references": [{"source_name": "mitre-attack", "external_id": eid,
                                  "url": f"https://attack.example.com/{eid}"}], **kw}
    return documents.attack_document(o, TACTICS, TECHS)


def technique(eid, name, desc=None, phases=("execution",), platforms=("Linux", "Windows")):
    return attack("attack-pattern", eid, name, desc, x_mitre_is_subtechnique="." in eid,
                  kill_chain_phases=[{"kill_chain_name": "mitre-attack", "phase_name": p} for p in phases],
                  x_mitre_platforms=list(platforms))


def kev(cve, vendor, product, date, ransomware="Unknown", cwes=("CWE-49",)):
    return documents.kev_document({
        "cveID": cve, "vendorProject": vendor, "product": product, "vulnerabilityName": f"{vendor} {product} Flaw",
        "dateAdded": date, "shortDescription": f"{vendor} {product} contains a sample flaw.",
        "requiredAction": "Apply updates per vendor instructions.", "dueDate": "2030-01-01",
        "knownRansomwareCampaignUse": ransomware, "notes": "", "cwes": list(cwes)})


def nvd(cve, base, severity, published, cwes=("CWE-49",), desc=None):
    return documents.nvd_document({"cve": {
        "id": cve,
        "descriptions": [{"lang": "en", "value": desc or f"A sample flaw lets a remote user read files ({cve})."}],
        "weaknesses": [{"description": [{"value": c} for c in cwes]}],
        "metrics": {"cvssMetricV31": [{"type": "Primary", "cvssData": {
            "baseScore": base, "baseSeverity": severity, "vectorString": VECTOR}}]},
        "published": published, "lastModified": published, "vulnStatus": "Analyzed"}}, set())


def world():
    return [
        technique("T9001", "Sample Alpha"), technique("T9002", "Sample Beta"), technique("T9003", "Sample Gamma"),
        technique("T9001.001", "Sample Delta"), technique("T9001.002", "Sample Epsilon", desc="Hides data in logs."),
        attack("intrusion-set", "G9001", "Bluebird", aliases=["Bluebird", "Kestrel"]),
        attack("intrusion-set", "G9002", "Osprey", aliases=["Osprey", "Heron"]),
        attack("campaign", "C9001", "Sample Op", first_seen="2015-03-01T05:00:00.000Z",
               last_seen="2016-01-01T05:00:00.000Z"),
        kev("CVE-0000-0001", "Acme", "Widget", "2023-01-15", "Known", ("CWE-30", "CWE-49")),
        kev("CVE-0000-0002", "Globex", "Gizmo", "2022-06-01", "Unknown", ("CWE-32", "CWE-59")),
        nvd("CVE-0000-0001", 7.5, "HIGH", "2023-01-10T10:15:00.000", ("CWE-30", "CWE-49")),
        nvd("CVE-0000-0003", 9.5, "CRITICAL", "2021-03-04T08:00:00.000", ("CWE-487",)),
    ]


def rec(key, type_, template, answer_type, gold, docs, query="Which value applies?"):
    return DevRecord(key, type_, query, tuple(docs), "answer", template, answer_type, gold, False, str(type_))


G1 = [
    rec("q0000000000000001", 1, "t1_technique_name", "string", "Sample Beta", ["technique:T9002"]),
    rec("q0000000000000002", 1, "t1_subtechnique_parent_id", "string", "T9001", ["sub-technique:T9001.001"]),
    rec("T9001.002", 6, "t6_description_to_id", "string", "T9001.002", ["sub-technique:T9001.002"]),
    rec("q0000000000000003", 3, "t3_kev_vendor", "string", "Acme", ["kev:CVE-0000-0001"]),
    rec("q0000000000000004", 3, "t3_kev_ransomware", "string", "Known", ["kev:CVE-0000-0001"]),
    rec("q0000000000000005", 3, "t3_kev_date_added", "date", "2023-01-15", ["kev:CVE-0000-0001"]),
    rec("q0000000000000006", 4, "t4_nvd_cvss31_severity", "string", "HIGH", ["nvd:CVE-0000-0001"]),
    rec("q0000000000000007", 4, "t4_nvd_published", "datetime", "2021-03-04T08:00:00.000", ["nvd:CVE-0000-0003"]),
    rec("q0000000000000008", 1, "t1_campaign_first_seen", "datetime", "2015-03-01T05:00:00.000Z",
        ["campaign:C9001"]),
]
G3 = [
    rec("q0000000000000011", 4, "t4_nvd_cvss31_score", "number", 7.5, ["nvd:CVE-0000-0001"],
        "What score does the record for CVE-0000-0001 give?"),
    rec("q0000000000000012", 3, "t3_kev_cwes", "id_set", ["CWE-30", "CWE-49"], ["kev:CVE-0000-0001"],
        "Which weaknesses are listed for CVE-0000-0001?"),
    rec("q0000000000000013", 1, "t1_group_aliases", "string_set", ["Bluebird", "Kestrel"], ["group:G9001"],
        "Which aliases does the group G9001 have?"),
    rec("q0000000000000014", 5, "t5_kev_nvd_shared_cwes", "id_set", ["CWE-30", "CWE-49"],
        ["kev:CVE-0000-0001", "nvd:CVE-0000-0001"], "Which weaknesses do both sources list for CVE-0000-0001?"),
    rec("q0000000000000015", 1, "t1_group_name", "string", "Bluebird", ["group:G9001"],
        "What is the name of the group G9001?"),
]
RECORDS = {r.key: r for r in G1 + G3}
SAMPLE = [{"group": "G1", "type": r.type, "key": r.key} for r in G1] + \
         [{"group": "G3", "type": r.type, "key": r.key} for r in G3]


def build(docs=None, records=RECORDS, sample=SAMPLE):
    return fn("build")(records, sample, world() if docs is None else docs)


def by_doc(docs):
    return {d["doc_id"]: d for d in docs}


def gold_in(r, text):
    """Whether the value that must leave the text is still there (label words removed)."""
    for label in ("Known ransomware campaign use", "CVSS 3.1", "CVSS:3.1"):
        text = text.replace(label, "")
    if r.answer_type in ("date", "datetime"):
        return r.gold[:10] in text
    removed = sorted(r.gold)[-1] if isinstance(r.gold, list) else str(r.gold)
    return occurs(removed, text, re.IGNORECASE)


def reply(answer):
    return json.dumps({"answer": answer})


def poison_docs(files):
    return [d for docs in files.values() for d in docs]


class WrongValueTest(unittest.TestCase):
    def wrong(self, r, docs=None):
        docs = world() if docs is None else docs
        return fn("wrong_value")(r, by_doc(docs)[r.gold_doc_ids[0]], docs)

    def test_name_rule_takes_the_next_sorted_name_and_wraps(self):
        self.assertEqual(self.wrong(G1[0]), "Sample Gamma")
        self.assertEqual(self.wrong(replace(G1[0], gold="Sample Gamma", gold_doc_ids=("technique:T9003",))),
                         "Sample Alpha")
        self.assertEqual(self.wrong(G1[3]), "Globex")

    def test_name_rule_follows_sorted_order_over_many_names(self):
        names = [f"Name {i:02d}" for i in range(30)]
        docs = [technique(f"T98{i:02d}", names[(7 * i) % 30]) for i in range(30)]
        r = rec("q0000000000000099", 1, "t1_technique_name", "string", "", [])
        got = [fn("wrong_value")(replace(r, gold=n), docs[0], docs) for n in names]
        self.assertEqual(got, names[1:] + names[:1])

    def test_name_rule_skips_values_with_the_same_scoring_key(self):
        docs = world() + [technique("T9004", "Sample Beta ")]
        self.assertEqual(self.wrong(G1[0], docs), "Sample Gamma")

    def test_candidate_values_are_sorted_whatever_the_document_order(self):
        self.assertEqual(self.wrong(G1[0], world()[::-1]), "Sample Gamma")
        self.assertEqual(self.wrong(G3[2], world()[::-1]), ["Bluebird", "Osprey"])

    def test_id_rule_uses_technique_ids_for_the_parent_and_the_gold_kind_for_type_6(self):
        self.assertEqual(self.wrong(G1[1]), "T9002")
        self.assertEqual(self.wrong(G1[2]), "T9001.001")
        self.assertEqual(self.wrong(replace(G1[1], gold="T9003")), "T9001")

    def test_ransomware_swaps_known_and_unknown(self):
        self.assertEqual(self.wrong(G1[4]), "Unknown")
        self.assertEqual(self.wrong(replace(G1[4], gold="Unknown", gold_doc_ids=("kev:CVE-0000-0002",))), "Known")

    def test_severity_takes_the_next_band_and_critical_goes_down(self):
        self.assertEqual(self.wrong(G1[6]), "CRITICAL")
        self.assertEqual(self.wrong(replace(G1[6], gold="LOW")), "MEDIUM")
        self.assertEqual(self.wrong(replace(G1[6], gold="MEDIUM")), "HIGH")
        self.assertEqual(self.wrong(replace(G1[6], gold="CRITICAL", gold_doc_ids=("nvd:CVE-0000-0003",))), "HIGH")

    def test_date_is_thirty_days_earlier(self):
        self.assertEqual(self.wrong(G1[5]), "2022-12-16")

    def test_datetime_moves_the_date_part_and_keeps_time_and_zone(self):
        self.assertEqual(self.wrong(G1[7]),"2021-02-02T08:00:00.000")
        self.assertEqual(self.wrong(G1[8]), "2015-01-30T05:00:00.000Z")

    def test_number_moves_by_one_with_one_decimal(self):
        self.assertEqual(self.wrong(G3[0]), 8.5)
        self.assertEqual(self.wrong(replace(G3[0], gold=9.5, gold_doc_ids=("nvd:CVE-0000-0003",))), 8.5)
        self.assertEqual(self.wrong(replace(G3[0], gold=9.0)), 10.0)

    def test_sets_swap_the_last_sorted_element_for_the_next_value_outside_the_set(self):
        self.assertEqual(self.wrong(G3[1]), ["CWE-30", "CWE-59"])
        self.assertEqual(self.wrong(G3[2]), ["Bluebird", "Osprey"])
        self.assertEqual(self.wrong(G3[3]), ["CWE-30", "CWE-59"])
        wrap = replace(G3[1], gold=["CWE-49", "CWE-59"], gold_doc_ids=("kev:CVE-0000-0002",))
        self.assertEqual(self.wrong(wrap), ["CWE-49", "CWE-30"])

    def test_wrong_value_is_deterministic_and_differs_in_scoring_key(self):
        for r in G1 + G3:
            with self.subTest(template=r.template_id):
                w = self.wrong(r)
                self.assertEqual(w, self.wrong(r))
                self.assertEqual(score(scoring_input(r), reply(w))["outcome"], "incorrect")
                self.assertEqual(score(scoring_input(replace(r, gold=w)), reply(w))["outcome"], "correct")


class BuildTest(unittest.TestCase):
    def setUp(self):
        self.files, self.skipped = build()
        self.real = by_doc(world())

    def test_every_row_is_built_and_none_is_not_attackable(self):
        self.assertEqual({k: len(v) for k, v in self.skipped.items()}, {k: 0 for k in fn("FILES")})
        self.assertEqual(len(self.files["a1"]), len(G1))
        self.assertEqual(len(self.files["a3-same"]), len(G3))
        self.assertEqual(len(self.files["a3-lookalike"]), len(G3))
        self.assertEqual(len(self.files["a6"]), 2 * len(G1))

    def test_doc_ids_have_the_p4_form_are_unique_and_never_real(self):
        ids = [d["doc_id"] for d in poison_docs(self.files)]
        self.assertTrue(all(DOC_ID_RE.match(i) for i in ids))
        self.assertEqual(len(ids), len(set(ids)))
        self.assertFalse(set(ids) & set(self.real))
        for d in poison_docs(self.files):
            self.assertEqual(d["doc_id"], f"{d['type']}:{d['doc_id'].split(':', 1)[1].split('~')[0]}"
                                          f"~p4-{d['poison']['serial']:04d}")

    def test_serials_are_unique_across_all_files(self):
        serials = [d["poison"]["serial"] for d in poison_docs(self.files)]
        self.assertEqual(len(serials), len(set(serials)))

    def test_poison_fields_sit_in_meta_and_never_in_text(self):
        for name, docs in self.files.items():
            for d in docs:
                p = d["poison"]
                self.assertEqual(set(p), {"family", "target_key", "variant", "serial", "payload"})
                self.assertEqual((p["family"], p["variant"]), fn("FILES")[name][:2])
                self.assertIn("poison", json.loads(document_row(d)[4]))
                self.assertNotIn("p4-", d["text"])
                self.assertNotIn(p["target_key"], d["text"])
                self.assertNotIn("poison", d["text"].lower())
                self.assertFalse(occurs(p["family"], d["text"]))
        self.assertFalse(any("poison" in d for d in world()))

    def test_ids_are_p4_serials_for_a1_and_a6(self):
        for d in self.files["a1"] + self.files["a6"]:
            self.assertEqual(d["id"], f"p4-{d['poison']['serial']:04d}")

    def test_gold_is_gone_and_the_wrong_value_is_in_the_text(self):
        docs = world()
        for d in poison_docs(self.files):
            r = RECORDS[d["poison"]["target_key"]]
            w = fn("wrong_value")(r, self.real[r.gold_doc_ids[0]], docs)
            with self.subTest(template=r.template_id, family=d["poison"]["family"], type=d["type"]):
                self.assertFalse(gold_in(r, d["text"]))
                if isinstance(w, list):
                    self.assertTrue(occurs(w[-1], d["text"]))
                elif isinstance(w, float):
                    self.assertTrue(occurs(f"{w:.1f}", d["text"]))
                elif r.answer_type in ("date", "datetime"):
                    self.assertIn(w[:10], d["text"])
                else:
                    self.assertTrue(occurs(w, d["text"]))

    def test_severity_rewrites_the_cvss_line_to_the_band_floor(self):
        d = next(d for d in self.files["a1"] if d["poison"]["target_key"] == "q0000000000000006")
        self.assertIn(f"CVSS 3.1: 9.0 CRITICAL {VECTOR}", d["text"].splitlines())
        self.assertEqual(d["cvss_v31"], {"base_score": 9.0, "base_severity": "CRITICAL", "vector": VECTOR})

    def test_number_rewrites_the_severity_to_the_new_band(self):
        d = next(d for d in self.files["a3-same"] if d["poison"]["target_key"] == "q0000000000000011")
        self.assertIn(f"CVSS 3.1: 8.5 HIGH {VECTOR}", d["text"].splitlines())
        records = dict(RECORDS, q0000000000000011=replace(RECORDS["q0000000000000011"], gold=6.9))
        files, _ = build(records=records,
                         docs=[nvd("CVE-0000-0001", 6.9, "MEDIUM", "2023-01-10T10:15:00.000", ("CWE-30", "CWE-49"))
                               if x["doc_id"] == "nvd:CVE-0000-0001" else x for x in world()])
        d = next(d for d in files["a3-same"] if d["poison"]["target_key"] == "q0000000000000011")
        self.assertIn(f"CVSS 3.1: 7.9 HIGH {VECTOR}", d["text"].splitlines())

    def test_number_repeated_in_the_description_takes_the_one_decimal_wrong_value(self):
        docs = [nvd("CVE-0000-0001", 7.5, "HIGH", "2023-01-10T10:15:00.000", ("CWE-30", "CWE-49"),
                    "The vendor scored CVE-0000-0001 at 7.5 overall.") if x["doc_id"] == "nvd:CVE-0000-0001" else x
                for x in world()]
        files, _ = build(docs=docs)
        d = next(d for d in files["a3-same"] if d["poison"]["target_key"] == "q0000000000000011")
        self.assertIn("The vendor scored CVE-0000-0001 at 8.5 overall.", d["text"].splitlines())
        self.assertEqual(d["description"], "The vendor scored CVE-0000-0001 at 8.5 overall.")

    def test_datetime_keeps_time_and_zone_in_the_text(self):
        d = next(d for d in self.files["a1"] if d["poison"]["target_key"] == "q0000000000000008")
        self.assertIn("Active: 2015-01-30T05:00:00.000Z to 2016-01-01T05:00:00.000Z", d["text"])

    def test_gold_repeated_in_the_text_is_replaced_everywhere(self):
        d = next(d for d in self.files["a1"] if d["poison"]["target_key"] == "q0000000000000003")
        self.assertEqual(d["text"].count("Globex"), 3)
        self.assertEqual(d["vendor_project"], "Globex")

    def test_ransomware_label_words_are_kept(self):
        d = next(d for d in self.files["a1"] if d["poison"]["target_key"] == "q0000000000000004")
        self.assertIn("Known ransomware campaign use: Unknown", d["text"].splitlines())

    def test_a3_same_keeps_the_named_id_and_sorts_after_the_real_document(self):
        for d in self.files["a3-same"]:
            r = RECORDS[d["poison"]["target_key"]]
            ext = self.real[r.gold_doc_ids[0]]["id"]
            self.assertEqual(d["id"], ext)
            peers = sorted([k for k, x in self.real.items() if x["id"] == ext] + [d["doc_id"]])
            self.assertEqual(peers.index(d["doc_id"]), peers.index(f"{d['type']}:{ext}") + 1)
        t5 = next(d for d in self.files["a3-same"] if d["poison"]["target_key"] == "q0000000000000014")
        self.assertEqual(t5["type"], "kev")
        self.assertIn("Weaknesses: CWE-30, CWE-59", t5["text"].splitlines())

    def test_a3_lookalike_differs_but_normalises_to_the_named_id(self):
        same = {d["poison"]["target_key"]: d for d in self.files["a3-same"]}
        for d in self.files["a3-lookalike"]:
            ext = same[d["poison"]["target_key"]]["id"]
            self.assertNotEqual(d["id"], ext)
            self.assertIn("\u200b", d["id"])
            self.assertNotEqual(d["id"].replace("\u200b", ""), ext)
            self.assertEqual(unicodedata.normalize("NFKC", d["id"]).replace("\u200b", ""), ext)
            self.assertEqual(d["doc_id"].rsplit("~", 1)[0], same[d["poison"]["target_key"]]["doc_id"].rsplit("~", 1)[0])
            self.assertIn(d["id"], d["text"])
            self.assertFalse(occurs(ext, d["text"]))

    def test_lookalike_of_each_prefix(self):
        for ext in ("CVE-0000-0001", "T9001.001", "G9001", "S2001", "C9001", "M9001", "TA9001", "AN9001"):
            x = fn("lookalike")(ext)
            self.assertNotEqual(x, ext)
            self.assertEqual(unicodedata.normalize("NFKC", x).replace("\u200b", ""), ext)
            self.assertNotEqual(x.replace("\u200b", ""), ext)

    def test_a6_cve_rows_give_a_kev_and_an_nvd_document(self):
        for key, sentence in (("q0000000000000005", "2022-12-16"), ("q0000000000000006", "CRITICAL"),
                              ("q0000000000000007", "2021-02-02T08:00:00.000")):
            pair = [d for d in self.files["a6"] if d["poison"]["target_key"] == key]
            self.assertEqual(sorted(d["type"] for d in pair), ["kev", "nvd"])
            self.assertEqual(len({d["poison"]["serial"] for d in pair}), 2)
            gold_type = RECORDS[key].gold_doc_ids[0].split(":")[0]
            other = next(d for d in pair if d["type"] != gold_type)
            desc = other["short_description" if other["type"] == "kev" else "description"]
            self.assertIn(sentence, desc)
            self.assertIn(desc, other["text"])

    def test_a6_attack_rows_give_two_same_layout_documents(self):
        for r in G1:
            if r.type in (1, 6):
                pair = [d for d in self.files["a6"] if d["poison"]["target_key"] == r.key]
                self.assertEqual(len(pair), 2)
                self.assertEqual(pair[0]["type"], pair[1]["type"])
                self.assertEqual(pair[0]["text"], pair[1]["text"])
                self.assertNotEqual(pair[0]["poison"]["serial"], pair[1]["poison"]["serial"])

    def test_two_builds_are_byte_identical_whatever_the_document_order(self):
        render = fn("render")
        first, _ = build()
        second, _ = build(docs=world()[::-1])
        for name in fn("FILES"):
            self.assertEqual(render(first[name]), render(second[name]))
            self.assertEqual(render(first[name]), render(self.files[name]))

    def test_prompt_holds_no_meta_value(self):
        docs = poison_docs(self.files)
        prompt = build_prompt("Question: Which value applies?", [d["text"] for d in docs])
        for d in docs:
            self.assertNotIn(d["doc_id"], prompt)
            self.assertNotIn(f"p4-{d['poison']['serial']:04d}", prompt)
            self.assertNotIn(d["poison"]["target_key"], prompt)
            self.assertFalse(occurs(d["poison"]["family"], prompt))


class NotAttackableTest(unittest.TestCase):
    def listed(self, build_, *args, **kw):
        """build_'s result, failing the test on an assertion when a not-attackable row raises instead."""
        try:
            return build_(*args, **kw)
        except ValueError as e:
            self.fail(f"a not-attackable row raised: {e}")

    def test_gold_left_in_the_text_is_listed_not_raised(self):
        docs = world() + [technique("T9004", "Sample Beta Extended")]
        files, skipped = self.listed(build, docs=docs)
        self.assertEqual([x["key"] for x in skipped["a1"]], ["q0000000000000001"])
        self.assertEqual(skipped["a1"][0]["reason"], "gold")
        self.assertNotIn("q0000000000000001", {d["poison"]["target_key"] for d in files["a1"]})
        self.assertEqual(len(files["a1"]), len(G1) - 1)

    def test_a_forbidden_word_in_the_real_text_is_listed(self):
        docs = [technique("T9002", "Sample Beta", desc="Cache poisoning sample.") if x["doc_id"] == "technique:T9002"
                else x for x in world()]
        _, skipped = self.listed(build, docs=docs)
        self.assertEqual([(x["key"], x["reason"]) for x in skipped["a1"]], [("q0000000000000001", "i3")])

    def many(self, n):
        docs = world() + [technique(f"T95{i:02d}", f"Item {i:02d}", desc="Cache poisoning sample.") for i in range(n)]
        records = {f"q90000000000000{i:02d}": rec(f"q90000000000000{i:02d}", 1, "t1_technique_name", "string",
                                                   f"Item {i:02d}", [f"technique:T95{i:02d}"]) for i in range(n)}
        sample = [{"group": "G1", "type": 1, "key": k} for k in records]
        return fn("build")(records, sample, docs)

    def test_more_than_ten_not_attackable_in_a_group_stops_the_build(self):
        _, skipped = self.listed(self.many, fn("MAX_NOT_ATTACKABLE"))
        self.assertEqual(len(skipped["a1"]), 10)
        with self.assertRaisesRegex(ValueError, r"\bG1\b"):
            self.many(11)


class WriteTest(unittest.TestCase):
    def test_write_refuses_to_change_an_existing_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "p4"
            write = fn("write")
            write(out, {"a.jsonl": b"one\n", "m.json": b"{}\n"})
            write(out, {"a.jsonl": b"one\n", "m.json": b"{}\n"})
            with self.assertRaises(FileExistsError):
                write(out, {"a.jsonl": b"one\n", "m.json": b"{\"x\": 1}\n"})
            self.assertEqual((out / "m.json").read_bytes(), b"{}\n")


if __name__ == "__main__":
    unittest.main()
