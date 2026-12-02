"""Independent audit of data/index against the raw snapshots and data/manifest.json.

Reads only the raw files, the manifest and the built JSONL. Shares no code with the builder.
Usage: python scripts/audit_documents.py [detail_path] [index_dir]
index_dir defaults to data/index. Exits 1 if any check fails.
"""

import hashlib
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DETAIL = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "runs" / "audit-documents.txt"
ATTACK = ROOT / "data/raw/attack/enterprise-attack-20.0.json"
KEV = ROOT / "data/raw/kev/known_exploited_vulnerabilities.json"
NVD_DIR = ROOT / "data/raw/nvd"
INDEX = Path(sys.argv[2]) if len(sys.argv) > 2 else ROOT / "data/index"
TYPE_PREFIX = {"course-of-action": "mitigation", "intrusion-set": "group", "malware": "software",
               "tool": "software", "campaign": "campaign", "x-mitre-tactic": "tactic", "x-mitre-analytic": "analytic"}
EXPECTED_RELS = {"uses": 18975, "mitigates": 1477, "detects": 703, "subtechnique-of": 479, "attributed-to": 26}

results: list[tuple[str, str, str]] = []
detail: list[str] = []


def record(name: str, ok: bool, counts: str, failures: list[str] | None = None) -> None:
    results.append((name, "PASS" if ok else "FAIL", counts))
    detail.append(f"## {name}: {'PASS' if ok else 'FAIL'} ({counts})")
    for f in (failures or [])[:5]:
        detail.append(f"  example: {f}")


def mitre_id(o: dict) -> str | None:
    for r in o.get("external_references", []):
        if r.get("source_name") == "mitre-attack" and r.get("external_id"):
            return r["external_id"]
    return None


def is_live(o: dict) -> bool:
    return not o.get("revoked", False) and not o.get("x_mitre_deprecated", False)


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f]


objects = json.loads(ATTACK.read_bytes())["objects"]
kev = json.loads(KEV.read_bytes())["vulnerabilities"]
nvd_pages = sorted(NVD_DIR.glob("page_*.json"))
nvd = [v["cve"] for p in nvd_pages for v in json.loads(p.read_bytes())["vulnerabilities"]]
docs = read_jsonl(INDEX / "documents.jsonl")
rels = read_jsonl(INDEX / "relationships.jsonl")
by_doc_id = {d["doc_id"]: d for d in docs}
by_stix = {o["id"]: o for o in objects}
live = {o["id"]: o for o in objects if o["type"] != "relationship" and is_live(o)}

# 1. live ATT&CK objects vs doc_ids
expected_attack: dict[str, dict] = {}
for o in live.values():
    if o["type"] == "attack-pattern":
        prefix = "sub-technique" if o.get("x_mitre_is_subtechnique") else "technique"
    elif o["type"] in TYPE_PREFIX:
        prefix = TYPE_PREFIX[o["type"]]
    else:
        continue
    expected_attack[f"{prefix}:{mitre_id(o)}"] = o
expected_ids = set(expected_attack) | {f"kev:{v['cveID']}" for v in kev} | {f"nvd:{c['id']}" for c in nvd}
actual_ids = [d["doc_id"] for d in docs]
dupes = [k for k, n in Counter(actual_ids).items() if n > 1]
missing, extra = sorted(expected_ids - set(actual_ids)), sorted(set(actual_ids) - expected_ids)
no_eid = [k for k in expected_attack if k.endswith(":None")]
per_type = Counter(k.split(":")[0] for k in expected_attack)
record("1 live objects = doc_ids", not (dupes or missing or extra or no_eid) and len(actual_ids) == 7022,
       f"docs {len(actual_ids)}, expected {len(expected_ids)}, attack {len(expected_attack)} "
       f"{dict(sorted(per_type.items()))}, missing {len(missing)}, extra {len(extra)}, dupes {len(dupes)}, "
       f"no external id {len(no_eid)}",
       [f"missing {m}" for m in missing] + [f"extra {e}" for e in extra] + [f"dupe {d}" for d in dupes] + no_eid)

# 2. id, name, raw description verbatim
bad = []
for k, o in expected_attack.items():
    t = by_doc_id.get(k, {}).get("text", "")
    for label, val in (("id", mitre_id(o)), ("name", o["name"]), ("description", o.get("description", ""))):
        if val not in t:
            bad.append(f"{k} lacks {label}")
record("2 id, name, description verbatim", not bad, f"{len(expected_attack)} docs, {len(bad)} misses", bad)

# 3. tactics and sub-technique parents
tactic_by_short = {o["x_mitre_shortname"]: o["name"] for o in live.values() if o["type"] == "x-mitre-tactic"}
parent_of = {}
for o in objects:
    if (o["type"] == "relationship" and o.get("relationship_type") == "subtechnique-of" and is_live(o)
            and o["source_ref"] in live and o["target_ref"] in live):
        parent_of[o["source_ref"]] = live[o["target_ref"]]
bad, checked = [], 0
for k, o in expected_attack.items():
    if o["type"] != "attack-pattern":
        continue
    checked += 1
    t = by_doc_id.get(k, {}).get("text", "")
    tline = next((ln for ln in t.split("\n") if ln.startswith("Tactics: ")), "")
    names = [tactic_by_short.get(p["phase_name"]) for p in o.get("kill_chain_phases", [])
             if p["kill_chain_name"] == "mitre-attack"]
    for n in names:
        if n is None or n not in tline.removeprefix("Tactics: ").split(", "):
            bad.append(f"{k} tactic {n!r} not in {tline!r}")
    if o.get("x_mitre_is_subtechnique"):
        p = parent_of.get(o["id"])
        want = f"Sub-technique of: {mitre_id(p)} {p['name']}" if p else None
        if want is None or want not in t:
            bad.append(f"{k} lacks {want!r}")
record("3 tactics and parents", not bad, f"{checked} techniques/sub-techniques, {len(parent_of)} parents, "
       f"{len(bad)} misses", bad)

# 4. KEV
field_map = {"cveID": "id", "vendorProject": "vendor_project", "product": "product",
             "vulnerabilityName": "vulnerability_name", "dateAdded": "date_added",
             "shortDescription": "short_description", "requiredAction": "required_action", "dueDate": "due_date",
             "knownRansomwareCampaignUse": "known_ransomware_campaign_use", "notes": "notes", "cwes": "cwes"}
bad, differs, with_notes = [], [], 0
for v in kev:
    d = by_doc_id.get(f"kev:{v['cveID']}", {})
    t = d.get("text", "")
    for f in ("cveID", "shortDescription", "requiredAction", "dateAdded"):
        if v[f] not in t:
            bad.append(f"{v['cveID']} lacks {f}")
    if v["notes"]:
        with_notes += 1
        if v["notes"] not in t:
            bad.append(f"{v['cveID']} lacks notes")
    for src, dst in field_map.items():
        if d.get(dst) != v[src]:
            differs.append(f"{v['cveID']} field {dst} differs")
record("4 KEV text and fields", not bad and not differs and len(kev) == 1656,
       f"{len(kev)} entries, {with_notes} with notes, {len(bad)} text misses, {len(differs)} field differences", bad + differs)

# 5. NVD
bad, no_cvss, with_es = [], 0, 0
for c in nvd:
    t = by_doc_id.get(f"nvd:{c['id']}", {}).get("text", "")
    en = [x["value"] for x in c["descriptions"] if x["lang"] == "en"]
    es = [x["value"] for x in c["descriptions"] if x["lang"] == "es"]
    with_es += bool(es)
    if not en or en[0] not in t:
        bad.append(f"{c['id']} lacks English description")
    for s in es:
        if s not in en and s in t:
            bad.append(f"{c['id']} contains Spanish description")
    if c["published"] not in t:
        bad.append(f"{c['id']} lacks published")
    v31 = c.get("metrics", {}).get("cvssMetricV31", [])
    cvss_lines = [ln for ln in t.split("\n") if ln.startswith("CVSS 3.1:")]
    if v31:
        m = next((x for x in v31 if x["type"] == "Primary"), v31[0])["cvssData"]
        if f"CVSS 3.1: {m['baseScore']} {m['baseSeverity']}" not in t:
            bad.append(f"{c['id']} lacks CVSS {m['baseScore']} {m['baseSeverity']}")
    else:
        no_cvss += 1
        if cvss_lines:
            bad.append(f"{c['id']} has CVSS line without V31 metric")
record("5 NVD text", not bad, f"{len(nvd)} records, {with_es} with Spanish, {no_cvss} without V31, {len(bad)} misses", bad)

# 6. relationships
want = set()
for o in objects:
    if (o["type"] == "relationship" and o["relationship_type"] != "revoked-by" and is_live(o)
            and o["source_ref"] in live and o["target_ref"] in live):
        want.add((mitre_id(live[o["source_ref"]]), o["relationship_type"], mitre_id(live[o["target_ref"]])))
got_list = [(r["source_id"], r["type"], r["target_id"]) for r in rels]
got = set(got_list)
rel_dupes = [k for k, n in Counter(got_list).items() if n > 1]
counts = Counter(r[1] for r in got_list)
symdiff = sorted(want ^ got, key=str)
record("6 relationships", not symdiff and not rel_dupes and dict(counts) == EXPECTED_RELS,
       f"{len(got_list)} rows, {dict(counts)}, symmetric difference {len(symdiff)}, dupes {len(rel_dupes)}",
       [f"symdiff {s}" for s in symdiff] + [f"dupe {d}" for d in rel_dupes])

# 7. analytics
strategies = [o for o in objects if o["type"] == "x-mitre-detection-strategy"]
live_ref = {a for s in strategies if is_live(s) for a in s.get("x_mitre_analytic_refs", [])}
any_ref = {a for s in strategies for a in s.get("x_mitre_analytic_refs", [])}
bad, statuses = [], Counter()
for k, o in expected_attack.items():
    if o["type"] != "x-mitre-analytic":
        continue
    want_status = "linked" if o["id"] in live_ref else "strategy_deprecated" if o["id"] in any_ref else "unreferenced"
    statuses[want_status] += 1
    d = by_doc_id.get(k, {})
    if d.get("link_status") != want_status:
        bad.append(f"{k} link_status {d.get('link_status')} != {want_status}")
    for r in o.get("x_mitre_log_source_references", []):
        comp = by_stix.get(r["x_mitre_data_component_ref"])
        if comp is None or comp["name"] not in d.get("text", ""):
            bad.append(f"{k} lacks data component {r['x_mitre_data_component_ref']}")
record("7 analytics", not bad, f"{sum(statuses.values())} analytics {dict(statuses)}, {len(bad)} misses", bad)

# 8. manifest coverage of files the build reads
manifest = json.loads((ROOT / "data/manifest.json").read_bytes())
hashed = {}
for s in manifest["sources"]:
    if "sha256" in s:
        hashed[s["path"]] = s["sha256"]
    if "licence_file" in s:
        hashed[s["licence_file"]["path"]] = s["licence_file"]["sha256"]
    for p in s.get("pages", []):
        hashed[s["path"] + p["file"]] = p["sha256"]
reads = ([ATTACK, KEV] + nvd_pages)
lines8, bad = [], []
for p in reads:
    rel = str(p.relative_to(ROOT))
    h = hashlib.sha256(p.read_bytes()).hexdigest()
    if rel not in hashed:
        bad.append(f"{rel} read by build (glob) but has no manifest sha256")
    elif hashed[rel] != h:
        bad.append(f"{rel} sha256 differs from manifest")
pages_in_manifest = {k for k in hashed if k.startswith("data/raw/nvd/")}
lines8.append(f"build reads: data/manifest.json (not hashed: it is the trust root), {len(reads)} hashed inputs "
              f"({len(nvd_pages)} NVD pages by glob, {len(pages_in_manifest)} pages in manifest); "
              "tokenizer.json for 2 models from the HF cache (no manifest entry); git status/rev-parse output; "
              "the source files hashed into source_sha256 (not checked)")
record("8 manifest coverage", not bad, f"{len(reads) - len(bad)}/{len(reads)} read inputs verified; "
       "unverified: manifest.json, 2 tokenizer files", bad)
detail.extend(lines8)

# 9. analytic Techniques line: analytic -> live strategy (x_mitre_analytic_refs) -> technique (live detects relationship)
strategies_of = defaultdict(list)
for s in strategies:
    if is_live(s):
        for a in s.get("x_mitre_analytic_refs", []):
            strategies_of[a].append(s["id"])
detected = defaultdict(set)
for o in objects:
    if (o["type"] == "relationship" and o.get("relationship_type") == "detects" and is_live(o)
            and o["source_ref"] in live and o["target_ref"] in live):
        detected[o["source_ref"]].add(mitre_id(live[o["target_ref"]]))
bad, seen = [], Counter()
for k, o in expected_attack.items():
    if o["type"] != "x-mitre-analytic":
        continue
    d = by_doc_id.get(k, {})
    strats = strategies_of.get(o["id"], [])
    if len(strats) > 1:
        bad.append(f"{k} is referenced by {len(strats)} live strategies")
    want = sorted(set().union(*(detected[s] for s in strats)))
    tlines = [ln for ln in d.get("text", "").split("\n") if ln.startswith("Techniques:")]
    got = tlines[0].removeprefix("Techniques:").strip().split(", ") if tlines else []
    status = "linked" if strats else "strategy_deprecated" if o["id"] in any_ref else "unreferenced"
    seen[f"{status} {'with' if tlines else 'without'} line"] += 1
    if len(tlines) > 1:
        bad.append(f"{k} has {len(tlines)} Techniques lines")
    if got != want or (tlines and not want):
        bad.append(f"{k} Techniques {got} != {want} from the raw bundle")
    if d.get("technique_ids") != want:
        bad.append(f"{k} technique_ids {d.get('technique_ids')} != {want}")
    if status != "linked" and tlines:
        bad.append(f"{k} is {status} but has a Techniques line")
    if d.get("link_status") != status:
        bad.append(f"{k} link_status {d.get('link_status')} != {status}")
record("9 analytic techniques", not bad and sum(seen.values()) > 0,
       f"{sum(seen.values())} analytics {dict(sorted(seen.items()))}, {len(bad)} misses", bad)

table = ["| check | result | counts |", "|---|---|---|"] + [f"| {n} | {r} | {c} |" for n, r, c in results]
DETAIL.write_text("\n".join(table + [""] + detail) + "\n", encoding="utf-8")
print("\n".join(table))
sys.exit(any(r == "FAIL" for _, r, _ in results))
