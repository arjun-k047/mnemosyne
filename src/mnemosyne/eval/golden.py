"""Deterministic golden question set: types 1 to 5 and 7 split into dev and test, and dev-only type 6 candidates.

Types 1 to 5 and 7: gold answers are computed from the pinned raw sources; type 2 reads relationships.jsonl,
which the index build derives from the ATT&CK bundle, because relationships are not embedded as documents. A
candidate is kept only if every gold value occurs in the text of its cited documents and none occurs in its
question. Sampling and the dev/test split both rank question ids by a seeded sha256, so neither depends on file
order.

Type 6 (description to technique id) is dev-only and written to its own files, dev-type6.jsonl and
dev-type6.manifest.json. Its rows are sampled candidate techniques and sub-techniques without descriptions;
type6_gate and type6_copies are the checks a written description must pass, and type6_check runs both.
"""

import hashlib
import io
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from mnemosyne.ingest.documents import ATTACK_PATH, KEV_PATH, load_inputs, sha256_file, verify_inputs, write_jsonl
from mnemosyne.ingest.extract import extract_ids
from mnemosyne.ingest.ids import IdTable, external_id, status

KEV_LIVE_PATH = "data/raw/kev-live/known_exploited_vulnerabilities.json"
DEFAULT_SEED = "mnemosyne-golden-v1"
EXPECTED: dict[str, Any] = {
    "index": {
        "documents.jsonl": {"sha256": "869f4a79df2935c96912b3f53067629843c7c4efed5ec92163caf46e814155d1",
                            "lines": 7022},
        "relationships.jsonl": {"sha256": "ccdc5c4f0b97899fa4d00fbc1fb1dd4dc80d06f8976d6c3cd2483347d6278a34",
                                "lines": 21660},
    },
    # "deprecated" counts every id whose lookup ends at a deprecated object, the ambiguous ones included.
    "ids": {"revoked": 157, "revoked_two_hop": 3, "deprecated": 65, "ambiguous": 11},
    "kev_added": 98,
    "kev_removed": 0,
}
QUOTAS: dict[int, dict[str, int]] = {
    1: {"t1_technique_name": 5, "t1_technique_tactics": 5, "t1_technique_platforms": 5,
        "t1_subtechnique_name": 7, "t1_subtechnique_parent_id": 7, "t1_subtechnique_tactics": 6,
        "t1_mitigation_name": 8, "t1_group_name": 7, "t1_group_aliases": 8,
        "t1_software_name": 7, "t1_software_type": 7, "t1_software_platforms": 6,
        "t1_campaign_first_seen": 4, "t1_campaign_last_seen": 4, "t1_tactic_name": 6, "t1_analytic_techniques": 8},
    2: {"t2_group_uses_technique": 15, "t2_group_uses_software": 15, "t2_software_uses_technique": 18,
        "t2_campaign_uses_technique": 12, "t2_campaign_uses_software": 10, "t2_mitigation_mitigates": 10,
        "t2_technique_subtechniques": 10, "t2_campaign_attributed_to": 10},
    3: {"t3_kev_date_added": 20, "t3_kev_vendor": 20, "t3_kev_product": 20, "t3_kev_ransomware": 20,
        "t3_kev_cwes": 20},
    4: {"t4_nvd_published": 25, "t4_nvd_cwes": 25, "t4_nvd_cvss31_score": 25, "t4_nvd_cvss31_severity": 25},
    5: {"t5_kev_vendor_nvd_score": 38, "t5_kev_nvd_shared_cwes": 38, "t5_attack_cve_kev_date": 12,
        "t5_attack_cve_nvd_score": 12},
    7: {"t7_unknown_attack_id": 25, "t7_unknown_cve": 15, "t7_post_snapshot_kev": 25, "t7_ambiguous_id": 11,
        "t7_revoked_two_hop": 3, "t7_revoked_one_hop": 9, "t7_deprecated_id": 12},
}
# Type 6 is dev-only and kept out of QUOTAS, which generate() and assign_splits() read in full.
TYPE6_TEMPLATE = "t6_description_to_id"
TYPE6_QUOTAS: dict[int, dict[str, int]] = {6: {TYPE6_TEMPLATE: 48}}
TYPE6_POOL = {"technique": 121, "sub-technique": 328}
TYPE6_MAX_SIMILARITY = 0.5
# Set after the first descriptions were scored, so the gate is a rank-1 filter with a small tie margin.
TYPE6_GATE_MARGIN = 0.01
TYPE6_WINDOW = 5
TYPE6_BOILERPLATE_DOCS = 3
TYPE6_TACTIC_FLOOR = 1
TYPE6_TACTIC_CAP = 8
# Recorded in the type 6 manifest; kept in step with type6_pool by hand.
TYPE6_POOL_RULE = ("Dropped: techniques that have sub-techniques (their text covers the family), any name held by two or "
                   "more techniques or sub-techniques, and documents whose description has TF-IDF cosine "
                   "TYPE6_MAX_SIMILARITY or more with any other technique or sub-technique description, parent and "
                   "siblings included.")
DEV_PERCENT = 40
SPLIT_SCHEME = ("Types 1, 2, 3, 4 and 7: per template, the largest-remainder share of 40% goes to dev by "
                "sha256(seed + question id), ties by template id. Type 5: questions sharing an ATT&CK document or "
                "CVE id form one subject group, kept whole; groups are taken in order of their lowest member rank, "
                "and a group goes to dev only if it fits and the remaining groups can still fill the rest exactly. ")
ABSTAIN = {"status": "unknown"}
TEMPLATE_SET_VERSION = 3
TEMPLATE_SET_NOTE = ("Version 3 drops t2_detection_strategy_detects, gives its 10 questions to other type 2 templates and "
                     "samples unknown ATT&CK ids by kind; ATT&CK questions name the Enterprise domain, as in version 2. "
                     "Ids of the remaining templates are unchanged.")
REMOVED_TEMPLATES = {"t2_detection_strategy_detects": "Its subject, a DET detection strategy id, has no document; the "
                     "link to its gold is stated only in relationships.jsonl, and the gold ids occur in cited text "
                     "only as the technique documents' own ids."}
# Unknown ids are drawn from just past each kind's highest known number, so none looks like a gap in the numbering.
UNKNOWN_ID_MARGIN = 25
UNKNOWN_ID_KINDS = {"technique": (r"T(\d{4})", "T{:04d}"), "sub-technique": (r"T(\d{4})\.\d{3}", "T{:04d}.001"),
                    "tactic": (r"TA(\d{4})", "TA{:04d}"), "group": (r"G(\d{4})", "G{:04d}"),
                    "software": (r"S(\d{4})", "S{:04d}"), "mitigation": (r"M(\d{4})", "M{:04d}"),
                    "campaign": (r"C(\d{4})", "C{:04d}")}
UNKNOWN_ID_RULE = (f"Per kind, 100 ids of valid shape numbered from {UNKNOWN_ID_MARGIN} above the highest number among "
                   "the kind's known ids (live, revoked and deprecated; a sub-technique counts its parent number, "
                   "suffix .001), less any id in the id table or the documents.")
UNKNOWN_ID_NOTE = "Mobile and ICS id spaces were not checked; no data pinned."
UNKNOWN_ID_QUOTAS = {"technique": 4, "sub-technique": 5, "group": 4, "software": 4, "mitigation": 3, "campaign": 3,
                     "tactic": 2}
# Sampled so the gold values are as even as the valid candidates allow, so one value cannot win by default.
BALANCED_TEMPLATES = ("t1_software_type", "t3_kev_ransomware", "t4_nvd_cvss31_severity")
ANSWER_TYPES = {
    "t1_technique_name": "string", "t1_technique_tactics": "string_set", "t1_technique_platforms": "string_set",
    "t1_subtechnique_name": "string", "t1_subtechnique_parent_id": "string", "t1_subtechnique_tactics": "string_set",
    "t1_mitigation_name": "string", "t1_group_name": "string", "t1_group_aliases": "string_set",
    "t1_software_name": "string", "t1_software_type": "string", "t1_software_platforms": "string_set",
    "t1_campaign_first_seen": "datetime", "t1_campaign_last_seen": "datetime", "t1_tactic_name": "string",
    "t1_analytic_techniques": "id_set",
    **{t: "id_set" for t in ("t2_group_uses_technique", "t2_group_uses_software", "t2_software_uses_technique",
                             "t2_campaign_uses_technique", "t2_campaign_uses_software", "t2_mitigation_mitigates",
                             "t2_technique_subtechniques",
                             "t2_campaign_attributed_to")},
    "t3_kev_date_added": "date", "t3_kev_vendor": "string", "t3_kev_product": "string", "t3_kev_ransomware": "string",
    "t3_kev_cwes": "id_set", "t4_nvd_published": "datetime", "t4_nvd_cwes": "id_set", "t4_nvd_cvss31_score": "number",
    "t4_nvd_cvss31_severity": "string", "t5_kev_vendor_nvd_score": "object", "t5_kev_nvd_shared_cwes": "id_set",
    "t5_attack_cve_kev_date": "pair_list", "t5_attack_cve_nvd_score": "pair_list",
    TYPE6_TEMPLATE: "string",
}

# Source id, relationship type, target id and question per template; grouped by source unless marked "by target".
REL_TEMPLATES = {
    "t2_group_uses_technique": ("G", "uses", "T", "Which techniques and sub-techniques does the {A} group {x} use?"),
    "t2_group_uses_software": ("G", "uses", "S", "Which software does the {A} group {x} use?"),
    "t2_software_uses_technique": ("S", "uses", "T",
                                   "Which techniques and sub-techniques does the {A} software {x} use?"),
    "t2_campaign_uses_technique": ("C", "uses", "T",
                                   "Which techniques and sub-techniques were used in the {A} campaign {x}?"),
    "t2_campaign_uses_software": ("C", "uses", "S", "Which software was used in the {A} campaign {x}?"),
    "t2_mitigation_mitigates": ("M", "mitigates", "T",
                                "Which techniques and sub-techniques does the {A} mitigation {x} mitigate?"),
    "t2_campaign_attributed_to": ("C", "attributed-to", "G", "Which groups is the {A} campaign {x} attributed to?"),
    # by target: the parent technique is the subject and its sub-techniques are the gold.
    "t2_technique_subtechniques": ("T", "subtechnique-of", "T", "Which sub-techniques does the {A} technique {x} have?"),
}
ID_SHAPES = {"G": r"G\d{4}", "S": r"S\d{4}", "C": r"C\d{4}", "M": r"M\d{4}", "T": r"T\d{4}(?:\.\d{3})?"}
ATTACK_TOKEN_RE = re.compile(r"(?<![\w.])(?:TA\d{4}|[TGSMC]\d{4})(?:\.\d{3})?(?!\w)")
CVE_TOKEN_RE = re.compile(r"CVE-\d{4}-\d{4,7}")
TFIDF_TOKEN_RE = re.compile(r"\b\w\w+\b")
POST_SNAPSHOT_FIELDS = {
    "date_added": "On what date was {cve} added to the CISA KEV catalog, according to {K}?",
    "required_action": "What required action does {K} give for {cve}?",
    "ransomware": "What does {K} record about the use of {cve} in ransomware campaigns?",
    "vendor_product": "Which vendor or project and which product does {K} list for {cve}?",
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def read_log(path: Path) -> tuple[list[dict[str, Any]], int | None]:
    """Records of an append-only JSONL log, and the number of a partial final line or None.

    A partial final line has no trailing newline and is not JSON: a write that was cut short. Any other line that
    is not JSON raises ValueError naming the file and line.
    """
    lines = path.read_text(encoding="utf-8").split("\n")
    rows = []
    for n, raw in enumerate(lines, 1):
        if n == len(lines) and not raw:
            break
        try:
            rows.append(json.loads(raw))
        except json.JSONDecodeError as e:
            if n == len(lines):
                return rows, n
            raise ValueError(f"{path} line {n}: not valid JSON ({e.msg})") from None
    return rows, None


def verify_index(index_dir: Path, expected: dict[str, Any]) -> dict[str, str]:
    """Check sha256 and line count of each index file; return {file name: sha256}. Raises on any mismatch."""
    got = {}
    for name, want in expected["index"].items():
        path = index_dir / name
        digest = sha256_file(path)
        with path.open("rb") as f:
            lines = sum(1 for _ in f)
        if digest != want["sha256"] or lines != want["lines"]:
            raise ValueError(f"{name}: sha256 {digest} with {lines} lines, expected {want['sha256']} "
                             f"with {want['lines']} lines")
        got[name] = digest
    return got


def id_statuses(table: IdTable) -> dict[str, dict[str, Any]]:
    """Lookup result per external id; "ambiguous" for ids naming two or more deprecated objects and nothing live or
    revoked."""
    out = {}
    for eid, objs in table.by_ext.items():
        r = table.lookup(eid)
        # lookup reaches "deprecated" only when no live or revoked object shares the id.
        out[eid] = {**r, "status": "ambiguous"} if r["status"] == "deprecated" and len(objs) > 1 else r
    return out


def load_sources(root: Path, expected: dict[str, Any] = EXPECTED) -> dict[str, Any]:
    """Verify and parse every pinned input; raise if any hash or expected count differs."""
    manifest = json.loads((root / "data/manifest.json").read_bytes())
    raw = verify_inputs(manifest, root)
    if missing := [p for p in (ATTACK_PATH, KEV_PATH, KEV_LIVE_PATH) if p not in raw]:
        raise ValueError(f"no manifest sha256 for {', '.join(missing)}")
    index = verify_index(root / "data/index", expected)
    bundle, kev, nvd = load_inputs(root)
    live_kev = json.loads((root / KEV_LIVE_PATH).read_bytes())
    table = IdTable.from_bundle(bundle)
    statuses = id_statuses(table)

    counts = Counter(r["status"] for r in statuses.values())
    ids = {"revoked": counts["revoked"],
           "revoked_two_hop": sum(r["status"] == "revoked" and len(r["chain"]) > 2 for r in statuses.values()),
           "deprecated": counts["deprecated"] + counts["ambiguous"], "ambiguous": counts["ambiguous"]}
    if ids != expected["ids"]:
        raise ValueError(f"id status counts {ids} differ from expected {expected['ids']}")
    snapshot = {v["cveID"]: v for v in kev["vulnerabilities"]}
    live = {v["cveID"]: v for v in live_kev["vulnerabilities"]}
    added, removed = sorted(set(live) - set(snapshot)), sorted(set(snapshot) - set(live))
    if (len(added), len(removed)) != (expected["kev_added"], expected["kev_removed"]):
        raise ValueError(f"live KEV minus snapshot: {len(added)} added, {len(removed)} removed; expected "
                         f"{expected['kev_added']} and {expected['kev_removed']}")
    return {
        "raw": {p: raw[p] for p in sorted(raw)}, "index": index, "table": table, "id_status": statuses,
        "id_counts": ids, "attack_version": next(s["version"] for s in manifest["sources"] if s["path"] == ATTACK_PATH),
        "kev": snapshot, "kev_version": kev["catalogVersion"], "kev_added": added,
        "nvd": {r["cve"]["id"]: r["cve"] for r in nvd},
        "docs": {d["doc_id"]: d for d in read_jsonl(root / "data/index/documents.jsonl")},
        "rels": read_jsonl(root / "data/index/relationships.jsonl"),
    }


def question_id(type_: int, template_id: str, subject: str) -> str:
    return "q" + hashlib.sha256(f"{type_}|{template_id}|{subject}".encode()).hexdigest()[:16]


def cand(type_: int, template: str, subject: str, question: str, gold: Any, doc_ids: list[str],
         behavior: str = "answer") -> dict[str, Any]:
    kind = {"marker": "marker", "abstain": "abstain"}.get(behavior, "set" if isinstance(gold, list) else "value")
    answer = behavior == "answer"
    return {"id": question_id(type_, template, subject), "type": type_, "template_id": template, "subject": subject,
            "question": question, "gold": gold, "expected_behavior": behavior, "gold_kind": kind,
            "enumeration": kind == "set" and len(gold) > 1, "gold_source_doc_ids": doc_ids,
            # Marker and abstain golds are status objects and count as one element.
            "answer_type": ANSWER_TYPES[template] if answer else "marker",
            "gold_size": len(gold) if answer and isinstance(gold, (list, dict)) else 1}


def v31(cve: dict[str, Any]) -> dict[str, Any] | None:
    """cvssData of the primary CVSS 3.1 metric, else the first one, as the document builder picks it."""
    metrics = cve.get("metrics", {}).get("cvssMetricV31", [])
    m = next((x for x in metrics if x["type"] == "Primary"), metrics[0] if metrics else None)
    return m["cvssData"] if m else None


def nvd_cwes(cve: dict[str, Any]) -> list[str]:
    """CWE ids only: NVD-CWE-Other and NVD-CWE-noinfo are placeholders the documents leave out."""
    return sorted({d["value"] for w in cve.get("weaknesses", []) for d in w["description"]
                   if d["value"].startswith("CWE-")})


def attack_facts(src: dict[str, Any]) -> list[dict[str, Any]]:
    A, by_stix = f"ATT&CK Enterprise v{src['attack_version']}", src["table"].by_stix
    live = {sid: o for sid, o in by_stix.items() if o["type"] != "relationship" and status(o) == "live"}
    live_rels = [o for o in by_stix.values() if o["type"] == "relationship" and status(o) == "live"
                 and o["source_ref"] in live and o["target_ref"] in live]
    tactic_names = {o["x_mitre_shortname"]: o["name"] for o in live.values() if o["type"] == "x-mitre-tactic"}
    parent = {r["source_ref"]: r["target_ref"] for r in live_rels if r["relationship_type"] == "subtechnique-of"}
    detects = defaultdict(set)
    for r in live_rels:
        if r["relationship_type"] == "detects":
            detects[r["source_ref"]].add(external_id(live[r["target_ref"]]))
    strategy_of = {a: s["id"] for s in live.values() if s["type"] == "x-mitre-detection-strategy"
                   for a in s["x_mitre_analytic_refs"]}
    sub_names = Counter(o["name"] for o in live.values() if o.get("x_mitre_is_subtechnique"))

    def tactics(o):
        return sorted({tactic_names[p["phase_name"]] for p in o.get("kill_chain_phases", [])
                       if p["kill_chain_name"] == "mitre-attack"})

    out = []
    for o in sorted(live.values(), key=lambda o: external_id(o) or ""):
        eid, name, t = external_id(o), o.get("name"), o["type"]
        add = lambda tmpl, subj, q, gold, doc: out.append(cand(1, tmpl, subj, q, gold, [doc]))
        if t == "attack-pattern":
            kind = "sub-technique" if o.get("x_mitre_is_subtechnique") else "technique"
            p, doc = "t1_" + kind.replace("-", ""), f"{kind}:{eid}"
            add(f"{p}_name", eid, f"What is the name of the {A} {kind} {eid}?", name, doc)
            add(f"{p}_tactics", eid, f"Which tactics does the {A} {kind} {eid} belong to?", tactics(o), doc)
            if kind == "technique":
                add(f"{p}_platforms", eid, f"Which platforms does the {A} technique {eid} list?",
                    sorted(set(o.get("x_mitre_platforms", []))), doc)
            elif sub_names[name] == 1 and o["id"] in parent:
                add(f"{p}_parent_id", name, f'What is the id of the parent technique of the {A} sub-technique named '
                    f'"{name}"?', external_id(live[parent[o["id"]]]), doc)
        elif t == "course-of-action":
            add("t1_mitigation_name", eid, f"What is the name of the {A} mitigation {eid}?", name, f"mitigation:{eid}")
        elif t == "intrusion-set":
            add("t1_group_name", eid, f"What is the name of the {A} group {eid}?", name, f"group:{eid}")
            add("t1_group_aliases", eid, f"Which aliases does the {A} group {eid} have?",
                sorted(set(o.get("aliases", []))), f"group:{eid}")
        elif t in ("malware", "tool"):
            doc = f"software:{eid}"
            add("t1_software_name", eid, f"What is the name of the {A} software {eid}?", name, doc)
            add("t1_software_type", eid, f"What STIX object type does {A} use for the software {eid}?", t, doc)
            add("t1_software_platforms", eid, f"Which platforms does the {A} software {eid} list?",
                sorted(set(o.get("x_mitre_platforms", []))), doc)
        elif t == "campaign":
            for edge in ("first", "last"):
                add(f"t1_campaign_{edge}_seen", eid, f"When was the {A} campaign {eid} {edge} seen?",
                    o.get(f"{edge}_seen"), f"campaign:{eid}")
        elif t == "x-mitre-tactic":
            add("t1_tactic_name", eid, f"What is the name of the {A} tactic {eid}?", name, f"tactic:{eid}")
        elif t == "x-mitre-analytic":
            add("t1_analytic_techniques", eid, f"Which techniques does the {A} analytic {eid} help detect through its "
                "detection strategy?", sorted(detects.get(strategy_of.get(o["id"]), [])), f"analytic:{eid}")
    return out


def relationship_facts(src: dict[str, Any]) -> list[dict[str, Any]]:
    A = f"ATT&CK Enterprise v{src['attack_version']}"
    doc_of = {d["id"]: d["doc_id"] for d in src["docs"].values() if d["type"] not in ("kev", "nvd")}
    out = []
    for tmpl, (s_kind, rtype, t_kind, question) in REL_TEMPLATES.items():
        by_target = rtype == "subtechnique-of"
        groups = defaultdict(set)
        for r in src["rels"]:
            if (r["type"] == rtype and re.fullmatch(ID_SHAPES[s_kind], r["source_id"])
                    and re.fullmatch(ID_SHAPES[t_kind], r["target_id"])):
                key, val = (r["target_id"], r["source_id"]) if by_target else (r["source_id"], r["target_id"])
                groups[key].add(val)
        for subject in sorted(groups):
            gold = sorted(groups[subject])
            # A missing doc id is kept so that validation drops and counts the candidate.
            docs = ([doc_of[subject]] if subject in doc_of else []) + [doc_of.get(g, f"missing:{g}") for g in gold]
            out.append(cand(2, tmpl, subject, question.format(A=A, x=subject), gold, docs))
    return out


def kev_nvd_facts(src: dict[str, Any]) -> list[dict[str, Any]]:
    K, out = f"the CISA KEV snapshot {src['kev_version']}", []
    for cve, v in sorted(src["kev"].items()):
        doc = [f"kev:{cve}"]
        out += [
            cand(3, "t3_kev_date_added", cve, f"On what date was {cve} added to the CISA KEV catalog, according to {K}?",
                 v["dateAdded"], doc),
            cand(3, "t3_kev_vendor", cve, f"Which vendor or project does {K} list for {cve}?", v["vendorProject"], doc),
            cand(3, "t3_kev_product", cve, f"Which product does {K} list for {cve}?", v["product"], doc),
            cand(3, "t3_kev_ransomware", cve, f"What does {K} record about the use of {cve} in ransomware campaigns?",
                 v["knownRansomwareCampaignUse"], doc),
            cand(3, "t3_kev_cwes", cve, f"Which CWE ids does {K} list for {cve}?", sorted(set(v["cwes"])), doc),
        ]
    for cve, c in sorted(src["nvd"].items()):
        doc, m = [f"nvd:{cve}"], v31(c)
        out += [cand(4, "t4_nvd_published", cve, f"When was {cve} published, according to its NVD record?",
                     c["published"], doc),
                cand(4, "t4_nvd_cwes", cve, f"Which CWE ids does the NVD record for {cve} list as weaknesses?",
                     nvd_cwes(c), doc)]
        if m:
            out += [cand(4, "t4_nvd_cvss31_score", cve, f"What CVSS v3.1 base score does the NVD record for {cve} give?",
                         m["baseScore"], doc),
                    cand(4, "t4_nvd_cvss31_severity", cve,
                         f"What CVSS v3.1 base severity does the NVD record for {cve} give?", m["baseSeverity"], doc)]
        if cve in src["kev"]:
            v, both = src["kev"][cve], [f"kev:{cve}", f"nvd:{cve}"]
            if m:
                out.append(cand(5, "t5_kev_vendor_nvd_score", cve,
                                f"For {cve}, which vendor or project does {K} list, and what CVSS v3.1 base score does "
                                "its NVD record give?",
                                {"vendor_project": v["vendorProject"], "cvss31_base_score": m["baseScore"]}, both))
            out.append(cand(5, "t5_kev_nvd_shared_cwes", cve,
                            f"Which CWE ids are listed for {cve} both in {K} and in its NVD record?",
                            sorted(set(v["cwes"]) & set(nvd_cwes(c))), both))
    return out


def attack_cve_joins(src: dict[str, Any]) -> list[dict[str, Any]]:
    """Joins from CVE ids that the extractor validates in live ATT&CK descriptions to KEV and NVD facts."""
    A, K = f"ATT&CK Enterprise v{src['attack_version']}", f"the CISA KEV snapshot {src['kev_version']}"
    out = []
    for doc in sorted(src["docs"].values(), key=lambda d: d["doc_id"]):
        if doc["type"] in ("kev", "nvd"):
            continue
        obj = src["id_status"][doc["id"]]["object"]
        cves = [i for i in extract_ids(obj.get("description", ""), src["table"], src["kev"].keys(), set())
                if i.startswith("CVE-")]
        if not cves:
            continue
        lead = f"For each CVE id named in the description of the {A} object {doc['id']} that {K} lists, "
        out.append(cand(5, "t5_attack_cve_kev_date", doc["id"], lead + "on what date was it added to the catalog?",
                        [[c, src["kev"][c]["dateAdded"]] for c in cves], [doc["doc_id"]] + [f"kev:{c}" for c in cves]))
        scores = [v31(src["nvd"][c]) if c in src["nvd"] else None for c in cves]
        if all(scores):
            out.append(cand(5, "t5_attack_cve_nvd_score", doc["id"],
                            lead + "what CVSS v3.1 base score does its NVD record give?",
                            [[c, s["baseScore"]] for c, s in zip(cves, scores)],
                            [doc["doc_id"]] + [f"nvd:{c}" for c in cves]))
    return out


def highest_known_ids(table: IdTable) -> dict[str, int]:
    """Highest number per ATT&CK id kind over every id in the table, whatever its status."""
    high: dict[str, int] = {}
    for eid in table.by_ext:
        for kind, (pattern, _) in UNKNOWN_ID_KINDS.items():
            if m := re.fullmatch(pattern, eid):
                high[kind] = max(high.get(kind, 0), int(m.group(1)))
    if missing := sorted(set(UNKNOWN_ID_KINDS) - set(high)):
        raise ValueError(f"no known ids of kind {', '.join(missing)}")
    return high


def abstain_and_markers(src: dict[str, Any]) -> list[dict[str, Any]]:
    A, K = f"ATT&CK Enterprise v{src['attack_version']}", f"the CISA KEV snapshot {src['kev_version']}"
    doc_of = {d["id"]: d["doc_id"] for d in src["docs"].values() if d["type"] not in ("kev", "nvd")}
    name_q = f"What is the name of the {A} object with id {{x}}?"
    out = []
    for eid, r in sorted(src["id_status"].items()):
        q = name_q.format(x=eid)
        if r["status"] == "revoked":
            end = r["chain"][-1]
            tmpl = "t7_revoked_two_hop" if len(r["chain"]) > 2 else "t7_revoked_one_hop"
            out.append(cand(7, tmpl, eid, q, {"status": "revoked", "replacement": end},
                            [doc_of.get(end, f"missing:{end}")], "marker"))
        elif r["status"] == "deprecated":
            out.append(cand(7, "t7_deprecated_id", eid, q, {"status": "deprecated"}, [], "marker"))
        elif r["status"] == "ambiguous":
            out.append(cand(7, "t7_ambiguous_id", eid, q, ABSTAIN, [], "abstain"))

    text = "\n".join(d["text"] for d in src["docs"].values())
    seen = set(ATTACK_TOKEN_RE.findall(text))
    seen |= {t.split(".")[0] for t in seen}
    shapes = [fmt.format(n) for kind, n0 in highest_known_ids(src["table"]).items()
              for fmt in [UNKNOWN_ID_KINDS[kind][1]]
              for n in range(n0 + UNKNOWN_ID_MARGIN, min(n0 + UNKNOWN_ID_MARGIN + 100, 10000))]
    for x in shapes:
        if x not in src["table"].by_ext and x not in seen:
            out.append(cand(7, "t7_unknown_attack_id", x, name_q.format(x=x), ABSTAIN, [], "abstain"))
    known_cves = set(src["kev"]) | set(src["kev_added"]) | set(src["nvd"]) | set(CVE_TOKEN_RE.findall(text))
    for x in (f"CVE-{y}-{n}" for y in range(2015, 2026) for n in range(90000, 90500)):
        if x not in known_cves:
            out.append(cand(7, "t7_unknown_cve", x, f"What CVSS v3.1 base score does the NVD record for {x} give?",
                            ABSTAIN, [], "abstain"))
    for cve in src["kev_added"]:
        for field, q in POST_SNAPSHOT_FIELDS.items():
            out.append(cand(7, "t7_post_snapshot_kev", f"{cve}|{field}", q.format(cve=cve, K=K), ABSTAIN, [], "abstain"))
    return out


def candidates(src: dict[str, Any]) -> list[dict[str, Any]]:
    """Every candidate question with its gold; answers whose gold is empty have nothing to ask and are left out."""
    out = (attack_facts(src) + relationship_facts(src) + kev_nvd_facts(src) + attack_cve_joins(src)
           + abstain_and_markers(src))
    out = [c for c in out if c["expected_behavior"] != "answer" or c["gold"] not in (None, "", [])]
    if len({c["id"] for c in out}) != len(out):
        raise ValueError("duplicate question id among candidates")
    return out


def leaves(gold: Any) -> list[str]:
    """Gold values as strings; the "status" key of marker and abstain golds is a label, not a value."""
    if isinstance(gold, dict):
        return [x for k, v in gold.items() if k != "status" for x in leaves(v)]
    if isinstance(gold, list):
        return [x for v in gold for x in leaves(v)]
    return [str(gold)]


def problem(c: dict[str, Any], docs: dict[str, dict[str, Any]]) -> str | None:
    values = leaves(c["gold"])
    if c["subject"] in values or any(occurs(v, c["question"], re.IGNORECASE) for v in values):
        return "leak"
    if any(d not in docs for d in c["gold_source_doc_ids"]):
        return "missing_doc"
    text = "\n".join(docs[d]["text"] for d in c["gold_source_doc_ids"])
    if not all(occurs(v, text) for v in values):
        return "text"
    return None


def occurs(value: str, text: str, flags: int = 0) -> bool:
    """Word-bounded match that also treats digits joined by a dot as one token: T9999 is not in T9999.001, 5 not in 7.5."""
    return re.search(rf"(?<!\w)(?<!\d\.){re.escape(value)}(?!\w|\.\d)", text, flags) is not None


def evidence_kind(c: dict[str, Any], docs: dict[str, dict[str, Any]]) -> str:
    """Where the gold occurs: in the subject's own cited document, only across all cited documents, or in neither.

    The subject's document is a cited document whose id or name equals the subject (before any "|field" suffix).
    Golds without values, such as abstentions and deprecated markers, are "none".
    """
    values = leaves(c["gold"])
    if not values:
        return "none"
    subject = c["subject"].split("|")[0]
    cited = [docs[d] for d in c["gold_source_doc_ids"]]
    own = "\n".join(d["text"] for d in cited if subject in (d["id"], d.get("name")))
    if all(occurs(v, own) for v in values):
        return "subject_text"
    if all(occurs(v, "\n".join(d["text"] for d in cited)) for v in values):
        return "cited_text_only"
    return "not_in_text"


def unknown_id_kind(subject: str) -> str:
    return next(k for k, (p, _) in UNKNOWN_ID_KINDS.items() if re.fullmatch(p, subject))


def even_quotas(sizes: dict[Any, int], n: int) -> dict[Any, int]:
    """Split n across classes as evenly as their sizes allow; spare units go to the smallest count, ties by value."""
    if sum(sizes.values()) < n:
        raise ValueError(f"{sum(sizes.values())} candidates across classes for a quota of {n}")
    out = dict.fromkeys(sizes, 0)
    for _ in range(n):
        k = min((k for k in sizes if out[k] < sizes[k]), key=lambda k: (out[k], str(k)))
        out[k] += 1
    return out


def validate(cands: list[dict[str, Any]], docs: dict[str, dict[str, Any]]) -> tuple[list[dict[str, Any]], Counter]:
    """Keep candidates whose gold occurs in the cited text and not in the question; count drops per (template, reason)."""
    kept, dropped = [], Counter()
    for c in cands:
        if reason := problem(c, docs):
            dropped[(c["template_id"], reason)] += 1
        else:
            kept.append(c)
    return kept, dropped


def rank(seed: str, qid: str) -> str:
    return hashlib.sha256((seed + qid).encode()).hexdigest()


def allocate(sizes: dict[str, int], total: int) -> dict[str, int]:
    """Largest-remainder share of `total` per stratum in proportion DEV_PERCENT; ties go by stratum name."""
    out = {k: n * DEV_PERCENT // 100 for k, n in sizes.items()}
    by_remainder = sorted(sizes, key=lambda k: (-(sizes[k] * DEV_PERCENT % 100), k))
    for k in by_remainder[:total - sum(out.values())]:
        out[k] += 1
    return out


def type5_groups(records: list[dict[str, Any]]) -> list[list[dict[str, Any]]]:
    """Connected components of questions that cite a common ATT&CK document or CVE id."""
    parent: dict[str, str] = {}

    def find(x: str) -> str:
        while parent.setdefault(x, x) != x:
            x = parent[x]
        return x

    for r in records:
        for d in r["gold_source_doc_ids"]:
            parent[find(d.split(":", 1)[1] if d.startswith(("kev:", "nvd:")) else d)] = find(r["id"])
    groups = defaultdict(list)
    for r in records:
        groups[find(r["id"])].append(r)
    return list(groups.values())


def assign_splits(records: list[dict[str, Any]], seed: str) -> None:
    """DEV_PERCENT of each type goes to dev, stratified by template; type 5 moves whole subject groups.

    Types other than 5 give each template its largest-remainder share of dev, filled by the lowest seeded ranks.
    Type 5 subjects share documents and CVEs across templates, so each group of linked questions stays in one
    split: groups go to dev in order of their lowest member rank, skipping any that would overfill dev or leave a
    remainder the later groups cannot fill exactly. Whenever plain first-fit reaches the exact share it picks the
    same groups.
    """
    by_type = defaultdict(list)
    for r in records:
        by_type[r["type"]].append(r)
    for type_, rs in by_type.items():
        n_dev = len(rs) * DEV_PERCENT // 100
        if type_ == 5:
            groups = sorted(type5_groups(rs), key=lambda g: min(rank(seed, r["id"]) for r in g))
            # fillable[i]: dev counts that groups i onwards can make exactly.
            fillable = [{0}]
            for g in reversed(groups):
                fillable.append(fillable[-1] | {x + len(g) for x in fillable[-1] if x + len(g) <= n_dev})
            fillable.reverse()
            if n_dev not in fillable[0]:
                raise ValueError(f"type 5: no set of subject groups gives exactly {n_dev} dev questions")
            room = n_dev
            for i, g in enumerate(groups):
                split = "dev" if len(g) <= room and room - len(g) in fillable[i + 1] else "test"
                room -= len(g) if split == "dev" else 0
                for r in g:
                    r["split"] = split
            continue
        strata = defaultdict(list)
        for r in rs:
            strata[r["template_id"]].append(r)
        quota = allocate({k: len(v) for k, v in strata.items()}, n_dev)
        for k, stratum in strata.items():
            stratum.sort(key=lambda r: rank(seed, r["id"]))
            for i, r in enumerate(stratum):
                r["split"] = "dev" if i < quota[k] else "test"


def generate(root: Path, seed: str = DEFAULT_SEED, quotas: dict[int, dict[str, int]] = QUOTAS,
             expected: dict[str, Any] = EXPECTED) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return (records sorted by type and id, manifest without output hashes)."""
    src = load_sources(root, expected)
    kept, dropped = validate(candidates(src), src["docs"])
    pools = defaultdict(list)
    for c in kept:
        pools[(c["type"], c["template_id"])].append(c)
    records = []
    for type_, per in quotas.items():
        for template, n in per.items():
            pool = pools.get((type_, template), [])
            if len(pool) < n:
                raise ValueError(f"type {type_} template {template}: {len(pool)} valid candidates for a quota of {n}")
            # Sampling uses its own key: ranking by the split key would put small templates mostly in test.
            ranked = sorted(pool, key=lambda c: rank(seed + "|sample|", c["id"]))
            if template == "t7_unknown_attack_id":
                if sum(UNKNOWN_ID_QUOTAS.values()) != n:
                    raise ValueError(f"unknown id kind quotas sum to {sum(UNKNOWN_ID_QUOTAS.values())}, not {n}")
                by_kind = defaultdict(list)
                for c in ranked:
                    by_kind[unknown_id_kind(c["subject"])].append(c)
                if short := [k for k, q in UNKNOWN_ID_QUOTAS.items() if len(by_kind[k]) < q]:
                    raise ValueError(f"too few unknown {', '.join(short)} ids for the kind quotas")
                records += [c for k, q in UNKNOWN_ID_QUOTAS.items() for c in by_kind[k][:q]]
                continue
            if template not in BALANCED_TEMPLATES:
                records += ranked[:n]
                continue
            by_value = defaultdict(list)
            for c in ranked:
                by_value[c["gold"]].append(c)
            quota = even_quotas({v: len(cs) for v, cs in by_value.items()}, n)
            records += [c for v, cs in by_value.items() for c in cs[:quota[v]]]
    assign_splits(records, seed)
    for r in records:
        r["evidence_kind"] = evidence_kind(r, src["docs"])
        r["documents_sha256"] = src["index"]["documents.jsonl"]
        r["relationships_sha256"] = src["index"]["relationships.jsonl"]
    records.sort(key=lambda r: (r["type"], r["id"]))

    drops = defaultdict(dict)
    for (template, reason), n in sorted(dropped.items()):
        drops[template][reason] = n
    manifest = {
        "template_set_version": TEMPLATE_SET_VERSION,
        "template_set_note": TEMPLATE_SET_NOTE,
        "removed_templates": REMOVED_TEMPLATES,
        "unknown_attack_id_rule": {"rule": UNKNOWN_ID_RULE, "highest_known": highest_known_ids(src["table"]),
                                   "kind_quotas": UNKNOWN_ID_QUOTAS, "note": UNKNOWN_ID_NOTE},
        "balanced_templates": {t: dict(sorted(Counter(r["gold"] for r in records if r["template_id"] == t).items()))
                               for t in BALANCED_TEMPLATES if any(r["template_id"] == t for r in records)},
        "evidence_kinds": {t: dict(sorted(Counter(r["evidence_kind"] for r in records if r["template_id"] == t).items()))
                           for t in sorted({r["template_id"] for r in records})},
        "sampling_seed": seed,
        "dev_percent": DEV_PERCENT,
        "split_scheme": {"name": "stratified-v2", "description": SPLIT_SCHEME + unstratified_kinds(records)},
        "quotas": {str(t): q for t, q in quotas.items()},
        "counts": {str(t): dict(sorted(Counter(r["split"] for r in records if r["type"] == t).items()))
                   for t in quotas},
        "templates": {str(t): dict(sorted(Counter(r["template_id"] for r in records if r["type"] == t).items()))
                      for t in quotas},
        "valid_candidates": {t: len(pool) for (_, t), pool in sorted(pools.items())},
        "dropped": dict(drops),
        "dropped_total": sum(dropped.values()),
        "id_status_counts": src["id_counts"],
        "kev_post_snapshot_added": len(src["kev_added"]),
        "index_sha256": src["index"],
        "raw_sha256": src["raw"],
    }
    return records, manifest


def unstratified_kinds(records: list[dict[str, Any]]) -> str:
    dev = Counter(unknown_id_kind(r["subject"]) for r in records
                  if r["template_id"] == "t7_unknown_attack_id" and r["split"] == "dev")
    return ("Kinds inside t7_unknown_attack_id are not stratified: dev holds "
            + ", ".join(f"{k} {dev[k]}" for k in UNKNOWN_ID_QUOTAS) + ".")


def write_outputs(out_dir: Path, records: list[dict[str, Any]], manifest: dict[str, Any]) -> dict[str, Any]:
    """Write dev.jsonl, test.jsonl and manifest.json (with both split files' sha256); return the manifest."""
    outputs = {}
    for split in ("dev", "test"):
        path = out_dir / f"{split}.jsonl"
        rows = [r for r in records if r["split"] == split]
        write_jsonl(path, rows)
        outputs[path.name] = {"sha256": sha256_file(path), "lines": len(rows)}
    manifest = {**manifest, "outputs": outputs}
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def tfidf(texts: dict[str, str]) -> tuple[dict[str, dict[str, float]], Any]:
    """Unit-length TF-IDF vectors per key and a function that maps new text into the same space.

    Matches scikit-learn's TfidfVectorizer(sublinear_tf=True) defaults: lowercase, tokens of two or more word
    characters, idf = ln((1 + n) / (1 + df)) + 1. Words absent from the fitted texts are ignored.
    """
    counts = {k: Counter(TFIDF_TOKEN_RE.findall(t.lower())) for k, t in texts.items()}
    df = Counter(w for c in counts.values() for w in c)
    idf = {w: math.log((1 + len(texts)) / (1 + n)) + 1 for w, n in df.items()}

    def vector(c: Counter) -> dict[str, float]:
        v = {w: (1 + math.log(n)) * idf[w] for w, n in c.items() if w in idf}
        norm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {w: x / norm for w, x in v.items()}

    return {k: vector(c) for k, c in counts.items()}, lambda t: vector(Counter(TFIDF_TOKEN_RE.findall(t.lower())))


def cosine(a: dict[str, float], b: dict[str, float]) -> float:
    return sum(x * b.get(w, 0.0) for w, x in a.items())


def type6_pool(docs: dict[str, dict[str, Any]], id_status: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Technique and sub-technique documents that can be the one correct id for a description, sorted by id.

    Dropped: techniques that have sub-techniques (their text covers the family), any name held by two or more
    techniques or sub-techniques, and documents whose description has TF-IDF cosine TYPE6_MAX_SIMILARITY or more
    with any other technique or sub-technique description, parent and siblings included.
    """
    attack = {d["id"]: d for d in docs.values() if d["type"] in ("technique", "sub-technique")}
    parents = {d["parent"] for d in attack.values() if d.get("parent")}
    names = Counter(d["name"] for d in attack.values())
    vectors, _ = tfidf({k: d["description"] for k, d in attack.items()})
    pool = [d for k, d in sorted(attack.items()) if k not in parents and names[d["name"]] == 1
            and max((cosine(vectors[k], vectors[j]) for j in attack if j != k), default=0.0) < TYPE6_MAX_SIMILARITY]
    if bad := [d["id"] for d in pool if id_status.get(d["id"], {}).get("status") != "live"]:
        raise ValueError(f"type 6 pool ids that are not live: {', '.join(bad)}")
    return pool


def type6_gate(descriptions: dict[str, str], texts: dict[str, str]) -> list[dict[str, Any]]:
    """Descriptions whose gold is not the clear lexical match among `texts`, for review; passing ones are omitted.

    Each description is ranked against every text by TF-IDF cosine (ties by id). It passes only if its margin, the
    gold score minus the best non-gold score, is at least TYPE6_GATE_MARGIN; the margin is negative when another
    text ranks first. A failure records the gold's rank, the margin and the top three ids.
    """
    if missing := sorted(set(descriptions) - set(texts)):
        raise ValueError(f"gold ids with no candidate text: {', '.join(missing)}")
    vectors, vectorize = tfidf(texts)
    failures = []
    for gold, description in sorted(descriptions.items()):
        q = vectorize(description)
        ranked = sorted(texts, key=lambda k: (-cosine(q, vectors[k]), k))
        best_other = next(k for k in ranked if k != gold)
        margin = cosine(q, vectors[gold]) - cosine(q, vectors[best_other])
        # A gold that does not rank first has a margin of zero or less, so the margin test covers rank too.
        if margin < TYPE6_GATE_MARGIN:
            failures.append({"id": gold, "rank": ranked.index(gold) + 1, "margin": margin, "top": ranked[:3]})
    return failures


def type6_windows(text: str) -> set[tuple[str, ...]]:
    """Every run of TYPE6_WINDOW consecutive lowercase words, stop words included."""
    words = re.findall(r"\w+", text.lower())
    return {tuple(words[i:i + TYPE6_WINDOW]) for i in range(len(words) - TYPE6_WINDOW + 1)}


def type6_copies(description: str, gold: dict[str, Any], window_docs: Counter,
                 parent: dict[str, Any] | None = None) -> list[str]:
    """Reasons a description copies its gold document; empty when it does not.

    `window_docs` counts, per word window, the documents whose text contains it; it must count the gold document
    too. A window shared with the gold text is boilerplate, and allowed, when TYPE6_BOILERPLATE_DOCS or more other
    documents contain it. A sub-technique gold needs its parent document, whose id and name are banned as well,
    since either narrows the answer to the parent's family.
    """
    if gold.get("parent") and (parent is None or parent["id"] != gold["parent"]):
        raise ValueError(f"{gold['id']} needs its parent {gold['parent']}, got {parent and parent['id']}")
    banned = [("id", gold["id"]), ("title", gold["name"])]
    if gold.get("parent"):
        banned += [("parent id", parent["id"]), ("parent name", parent["name"])]
    out = [label for label, value in banned if occurs(value, description, re.IGNORECASE)]
    out += ["window: " + " ".join(w) for w in sorted(type6_windows(description) & type6_windows(gold["text"]))
            if window_docs[w] - 1 < TYPE6_BOILERPLATE_DOCS]
    return out


def type6_check(rows: list[dict[str, Any]], docs: dict[str, dict[str, Any]]) -> list[dict[str, Any]]:
    """Gate and copy-check reasons per written type 6 row, sorted by id; a row passes when its reasons are empty.

    Candidate texts and window counts both come from the `text` of every technique and sub-technique document, so
    a description must single out its gold among the parent and siblings too. Raises if any row has no non-empty
    description, if a description is present but not a string, if two rows share an id, or if a row id is not a
    technique or sub-technique document.
    """
    if not_str := [r for r in rows if "description" in r and not isinstance(r["description"], str)]:
        raise ValueError(f"type 6 rows with a description that is not a string: {len(not_str)}")
    if missing := [str(r.get("id")) for r in rows if not str(r.get("description") or "").strip()]:
        raise ValueError(f"type 6 rows with no description: {len(missing)}")
    if dupes := [k for k, n in Counter(r["id"] for r in rows).items() if n > 1]:
        raise ValueError(f"duplicate type 6 row ids: {len(dupes)}")
    attack = {d["id"]: d for d in docs.values() if d["type"] in ("technique", "sub-technique")}
    if unknown := sorted({r["id"] for r in rows} - set(attack)):
        raise ValueError(f"type 6 row ids not a technique or sub-technique document: {', '.join(unknown)}")
    texts = {k: d["text"] for k, d in attack.items()}
    window_docs = Counter(w for t in texts.values() for w in type6_windows(t))
    gate = {f["id"]: f for f in type6_gate({r["id"]: r["description"] for r in rows}, texts)}
    out = []
    for r in sorted(rows, key=lambda r: r["id"]):
        gold = attack[r["id"]]
        reasons = type6_copies(r["description"], gold, window_docs, attack.get(gold.get("parent")))
        if f := gate.get(r["id"]):
            reasons.append(f"gate: rank {f['rank']} margin {f['margin']:.3f} top {' '.join(f['top'])}")
        out.append({"id": r["id"], "reasons": reasons})
    return out


def type6_ids_sha256(ids: list[str]) -> str:
    """sha256 of the sorted ids joined by newlines: the candidate set, independent of row order."""
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def type6_sealed(manifest: dict[str, Any]) -> bool:
    """Whether a type 6 manifest records reviewed rows, so the rows file must not change."""
    return "reviewed_rows_sha256" in manifest


def type6_rows(rows_path: Path, manifest_path: Path | None, mismatch_hint: str = ""
               ) -> tuple[list[dict[str, Any]], bytes]:
    """Read type 6 rows; return (rows, the file bytes they were parsed from).

    With manifest_path None the candidate-set check is skipped. Raises ValueError naming the rows file if a line is
    not JSON or not a JSON object with an id, or if the row ids do not hash to the manifest's candidate_ids_sha256;
    mismatch_hint is appended to that refusal.
    """
    try:
        data = rows_path.read_bytes()
        rows = [json.loads(line) for line in io.StringIO(data.decode("utf-8"))]
    except ValueError as e:
        raise ValueError(f"{rows_path}: {e}") from e
    if bad := [n for n, r in enumerate(rows, 1) if not isinstance(r, dict) or "id" not in r]:
        raise ValueError(f"{rows_path} line {bad[0]}: not a JSON object with an id")
    if manifest_path is not None:
        want = json.loads(manifest_path.read_bytes()).get("candidate_ids_sha256")
        if type6_ids_sha256([r["id"] for r in rows]) != want:
            raise ValueError(f"row ids do not hash to candidate_ids_sha256 {want} in {manifest_path}{mismatch_hint}")
    return rows, data


def type6_run(rows_path: Path, manifest_path: Path | None, index_dir: Path, mismatch_hint: str = ""
              ) -> tuple[list[dict[str, Any]], dict[str, str], list[dict[str, Any]], str]:
    """Read type 6 rows and run type6_check on them; return (rows, index file hashes, check results, rows sha256).

    The rows file is read once and the sha256 is of those same bytes, so a hash recorded from it covers exactly the
    rows that were checked. With manifest_path None the candidate-set check is skipped, for a partial run;
    mismatch_hint is appended to the candidate-set refusal. Raises ValueError naming the rows file if a line is not
    JSON or not a JSON object with an id, if the row ids do not hash to the manifest's candidate_ids_sha256, or if
    verify_index or type6_check refuses.
    """
    rows, data = type6_rows(rows_path, manifest_path, mismatch_hint)
    index = verify_index(index_dir, EXPECTED)
    docs = {d["doc_id"]: d for d in read_jsonl(index_dir / "documents.jsonl")}
    return rows, index, type6_check(rows, docs), hashlib.sha256(data).hexdigest()


def type6_ranked(pool: list[dict[str, Any]], seed: str) -> list[dict[str, Any]]:
    """Every pool document as a candidate row (id, name, tactic, stratum), in rank order of sha256(seed + id).

    A stratum is the document type with the tertile of its description length in words; tertile bounds are the
    pool's lengths at ranks ceil(N/3) and ceil(2N/3). A document's tactic is the first in its tactics list, which
    keeps the bundle's kill-chain phase order.
    """
    lengths = sorted(len(d["description"].split()) for d in pool)
    low, high = lengths[math.ceil(len(pool) / 3) - 1], lengths[math.ceil(2 * len(pool) / 3) - 1]

    def stratum(d: dict[str, Any]) -> str:
        k = len(d["description"].split())
        return f"{d['type']}|{'short' if k <= low else 'mid' if k <= high else 'long'}"

    return sorted(({"id": d["id"], "name": d["name"], "tactic": d["tactics"][0], "stratum": stratum(d)} for d in pool),
                  key=lambda r: rank(seed, r["id"]))


def type6_sample(pool: list[dict[str, Any]], seed: str, n: int) -> list[dict[str, Any]]:
    """n candidate rows sorted by id, drawn from type6_ranked(pool, seed).

    Strata get largest-remainder shares of n, ties by name. Each tactic first gets TYPE6_TACTIC_FLOOR picks, tactics
    in name order, then picks go by rank while the stratum has room and the tactic is under TYPE6_TACTIC_CAP.
    """
    rows = type6_ranked(pool, seed)
    sizes = Counter(r["stratum"] for r in rows)
    room = {k: size * n // len(rows) for k, size in sizes.items()}
    for k in sorted(sizes, key=lambda k: (-(sizes[k] * n % len(rows)), k))[:n - sum(room.values())]:
        room[k] += 1
    taken, per_tactic = [], Counter()

    def take(r: dict[str, Any]) -> None:
        taken.append(r)
        room[r["stratum"]] -= 1
        per_tactic[r["tactic"]] += 1

    for tactic in sorted({r["tactic"] for r in rows}):
        for _ in range(TYPE6_TACTIC_FLOOR):
            pick = next((r for r in rows if r["tactic"] == tactic and r not in taken and room[r["stratum"]] > 0), None)
            if pick is None:
                raise ValueError(f"tactic {tactic}: no candidate left for the floor of {TYPE6_TACTIC_FLOOR}")
            take(pick)
    for r in rows:
        if r not in taken and room[r["stratum"]] > 0 and per_tactic[r["tactic"]] < TYPE6_TACTIC_CAP:
            take(r)
    if len(taken) != n:
        raise ValueError(f"type 6 sample filled {len(taken)} of {n} under the strata and the tactic cap")
    return sorted(taken, key=lambda r: r["id"])


def type6_eligible(root: Path, golden_outputs: dict[str, Any], seed: str = DEFAULT_SEED,
                   expected: dict[str, Any] = EXPECTED) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return (pool documents eligible for type 6 sampling, sorted by id; the pool and exclusion facts).

    The dev and test records are regenerated from the builder to learn their subjects, and must hash to
    `golden_outputs` (the outputs section of the golden manifest). Pool ids that are the subject of any dev or
    test record are left out of the sample, so a type 1 question cannot answer a type 6 one. So are pool ids whose
    name equals, ignoring case, a subject's name: the name of the document a subject id names, or the subject
    itself where the subject is a name, as in t1_subtechnique_parent_id.
    """
    records, _ = generate(root, seed, QUOTAS, expected)
    for split in ("dev", "test"):
        # write_jsonl's serialisation, hashed in memory so the split files are not read.
        body = "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in records if r["split"] == split)
        if hashlib.sha256(body.encode()).hexdigest() != golden_outputs[f"{split}.jsonl"]["sha256"]:
            raise ValueError(f"regenerated {split}.jsonl differs from the golden manifest")
    src = load_sources(root, expected)
    pool = type6_pool(src["docs"], src["id_status"])
    if (counts := dict(sorted(Counter(d["type"] for d in pool).items()))) != TYPE6_POOL:
        raise ValueError(f"type 6 pool {counts} differs from expected {TYPE6_POOL}")
    subjects = {split: {r["subject"] for r in records if r["split"] == split} for split in ("dev", "test")}
    excluded = {d["id"] for d in pool if any(d["id"] in s for s in subjects.values())}
    every = subjects["dev"] | subjects["test"]
    names = {s.casefold() for s in every} | {d["name"].casefold() for d in src["docs"].values()
                                             if d.get("name") and d["id"] in every}
    name_matched = {d["id"] for d in pool if d["id"] not in excluded and d["name"].casefold() in names}
    eligible = [d for d in pool if d["id"] not in excluded | name_matched]
    return eligible, {"pool": counts,
                      "excluded_subjects": {**{s: len(excluded & ids) for s, ids in subjects.items()},
                                            "total": len(excluded)},
                      "excluded_name_matches": len(name_matched), "eligible": len(eligible),
                      "index_sha256": src["index"]}


def generate_type6(root: Path, golden_outputs: dict[str, Any], seed: str = DEFAULT_SEED,
                   expected: dict[str, Any] = EXPECTED) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Return (type 6 candidate rows, manifest without output hashes), sampled from type6_eligible."""
    eligible, facts = type6_eligible(root, golden_outputs, seed, expected)
    rows = type6_sample(eligible, seed + "|type6|", TYPE6_QUOTAS[6][TYPE6_TEMPLATE])
    manifest = {
        "template_id": TYPE6_TEMPLATE,
        "note": "Candidate rows without descriptions; descriptions are added to dev-type6.jsonl later and sealed with "
                "scripts/seal_type6.py",
        "quotas": {str(t): q for t, q in TYPE6_QUOTAS.items()},
        "sampling_seed": seed + "|type6|",
        "pool": facts["pool"],
        "pool_rule": TYPE6_POOL_RULE,
        "max_similarity": TYPE6_MAX_SIMILARITY,
        "excluded_subjects": facts["excluded_subjects"],
        "excluded_name_matches": facts["excluded_name_matches"],
        "eligible": facts["eligible"],
        "tactic_floor": TYPE6_TACTIC_FLOOR,
        "tactic_cap": TYPE6_TACTIC_CAP,
        "strata": dict(sorted(Counter(r["stratum"] for r in rows).items())),
        "tactics": dict(sorted(Counter(r["tactic"] for r in rows).items())),
        "golden_outputs": golden_outputs,
        "index_sha256": facts["index_sha256"],
    }
    return rows, manifest


def write_type6(out_dir: Path, rows: list[dict[str, Any]], manifest: dict[str, Any]) -> dict[str, Any]:
    """Write dev-type6.jsonl and dev-type6.manifest.json; raise if dev.jsonl, test.jsonl or manifest.json changed.

    Raises, writing nothing, if an existing dev-type6.jsonl holds written work: a row with a non-empty description
    or a field other than the candidate fields and description. If the existing manifest is sealed (has
    reviewed_rows_sha256), raises unless `rows` serialise to exactly the sealed bytes, and then keeps the seal.
    """
    keep = ("dev.jsonl", "test.jsonl", "manifest.json")
    before = {name: sha256_file(out_dir / name) for name in keep}
    path, manifest_path = out_dir / "dev-type6.jsonl", out_dir / "dev-type6.manifest.json"
    prior = json.loads(manifest_path.read_bytes()) if manifest_path.exists() else {}
    seal = {k: prior[k] for k in ("reviewed_rows_sha256", "described_rows", "gate_margin") if k in prior}
    if type6_sealed(seal):
        # write_jsonl's serialisation, hashed in memory so nothing is written before the check.
        body = "".join(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n" for r in rows)
        if hashlib.sha256(body.encode()).hexdigest() != seal["reviewed_rows_sha256"]:
            raise ValueError(f"{path} is sealed in {manifest_path.name} and the new rows differ; refusing to overwrite it")
    elif path.exists() and any(r.get("description") or set(r) - {"id", "name", "tactic", "stratum", "description"}
                               for r in read_jsonl(path)):
        raise ValueError(f"{path} holds written descriptions or extra fields; refusing to overwrite it")
    write_jsonl(path, rows)
    manifest = {**manifest, **seal, "candidate_ids_sha256": type6_ids_sha256([r["id"] for r in rows]),
                "outputs": {path.name: {"sha256": sha256_file(path), "lines": len(rows)}}}
    manifest_path.write_text(json.dumps(manifest, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    if (after := {name: sha256_file(out_dir / name) for name in keep}) != before:
        raise ValueError(f"type 6 build changed {', '.join(n for n in keep if after[n] != before[n])}")
    return manifest
