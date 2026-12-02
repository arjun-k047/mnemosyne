"""Build retrieval documents and the relationship table from the pinned ATT&CK, KEV and NVD inputs.

Documents are never split or truncated. Detection strategies and data components are not documents:
they appear only as links on analytics. Relationships are kept in their own table.
"""

import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

from mnemosyne.ingest.ids import IdTable, external_id, status

ATTACK_PATH = "data/raw/attack/enterprise-attack-20.0.json"
KEV_PATH = "data/raw/kev/known_exploited_vulnerabilities.json"
NVD_DIR = "data/raw/nvd"
DOCUMENT_STIX_TYPES = {"attack-pattern", "course-of-action", "intrusion-set", "malware", "tool", "campaign",
                       "x-mitre-tactic"}


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_inputs(manifest: dict[str, Any], root: Path) -> dict[str, str]:
    """Check every sha256 the manifest records; return {relative path: sha256}. Raises on any mismatch."""
    expected = {}
    for src in manifest["sources"]:
        if "sha256" in src:
            expected[src["path"]] = src["sha256"]
        if "licence_file" in src:
            expected[src["licence_file"]["path"]] = src["licence_file"]["sha256"]
        for page in src.get("pages", []):
            expected[src["path"] + page["file"]] = page["sha256"]
        if "pages" in src:
            listed = {page["file"] for page in src["pages"]}
            unlisted = sorted(p.name for p in (root / src["path"]).glob("page_*.json") if p.name not in listed)
            if unlisted:
                raise ValueError(f"pages not in manifest: {', '.join(src['path'] + p for p in unlisted)}")
    bad = [p for p, h in expected.items() if sha256_file(root / p) != h]
    if bad:
        raise ValueError(f"sha256 mismatch against manifest: {', '.join(bad)}")
    return expected


def load_inputs(root: Path) -> tuple[dict[str, Any], dict[str, Any], list[dict[str, Any]]]:
    bundle = json.loads((root / ATTACK_PATH).read_bytes())
    kev = json.loads((root / KEV_PATH).read_bytes())
    nvd = [v for p in sorted((root / NVD_DIR).glob("page_*.json")) for v in json.loads(p.read_bytes())["vulnerabilities"]]
    return bundle, kev, nvd


def attack_url(obj: dict[str, Any]) -> str:
    return next(r["url"] for r in obj["external_references"] if r.get("source_name") == "mitre-attack")


def lines(*parts: str | None) -> str:
    return "\n".join(p for p in parts if p)


def labelled(label: str, values: list[str]) -> str | None:
    return f"{label}: {', '.join(values)}" if values else None


def attack_document(o: dict[str, Any], tactic_names: dict[str, str], technique_names: dict[str, str]
                    ) -> dict[str, Any] | None:
    """Document for a live ATT&CK object, or None for object types that are not documents."""
    if o["type"] not in DOCUMENT_STIX_TYPES:
        return None
    eid, name, desc = external_id(o), o["name"], o.get("description", "")
    base = {"id": eid, "name": name, "description": desc, "url": attack_url(o)}
    match o["type"]:
        case "attack-pattern":
            dtype = "sub-technique" if o.get("x_mitre_is_subtechnique") else "technique"
            phases = [p["phase_name"] for p in o.get("kill_chain_phases", []) if p["kill_chain_name"] == "mitre-attack"]
            if missing := [p for p in phases if p not in tactic_names]:
                raise ValueError(f"{eid} names tactics with no live tactic object: {', '.join(missing)}")
            tactics = [tactic_names[p] for p in phases]
            platforms = o.get("x_mitre_platforms", [])
            doc = {**base, "tactics": tactics, "platforms": platforms}
            parent_line = None
            if dtype == "sub-technique":
                doc["parent"] = eid.split(".")[0]
                if doc["parent"] not in technique_names:
                    raise ValueError(f"{eid} has no live parent technique {doc['parent']}")
                parent_line = f"Sub-technique of: {doc['parent']} {technique_names[doc['parent']]}"
            text = lines(f"{eid} {name}", parent_line, labelled("Tactics", tactics), labelled("Platforms", platforms),
                         desc)
        case "course-of-action":
            dtype, doc = "mitigation", base
            text = lines(f"{eid} {name}", desc)
        case "intrusion-set":
            aliases = o.get("aliases", [])
            dtype, doc = "group", {**base, "aliases": aliases}
            text = lines(f"{eid} {name}", labelled("Aliases", aliases), desc)
        case "malware" | "tool":
            aliases, platforms = o.get("x_mitre_aliases", []), o.get("x_mitre_platforms", [])
            dtype = "software"
            doc = {**base, "software_type": o["type"], "aliases": aliases, "platforms": platforms}
            text = lines(f"{eid} {name} ({o['type']})", labelled("Aliases", aliases),
                         labelled("Platforms", platforms), desc)
        case "campaign":
            aliases, first, last = o.get("aliases", []), o.get("first_seen"), o.get("last_seen")
            dtype = "campaign"
            doc = {**base, "aliases": aliases, "first_seen": first, "last_seen": last}
            text = lines(f"{eid} {name}", labelled("Aliases", aliases),
                         f"Active: {first or 'unknown'} to {last or 'unknown'}" if first or last else None, desc)
        case "x-mitre-tactic":
            dtype, doc = "tactic", {**base, "shortname": o["x_mitre_shortname"]}
            text = lines(f"{eid} {name}", desc)
    return {**doc, "doc_id": f"{dtype}:{eid}", "type": dtype, "text": text}


def analytic_document(o: dict[str, Any], strategy: dict[str, Any] | None, technique_ids: list[str],
                      by_stix: dict[str, dict[str, Any]], link_status: str) -> dict[str, Any]:
    eid, name, desc = external_id(o), o["name"], o.get("description", "")
    platforms = o.get("x_mitre_platforms", [])
    log_sources = []
    for r in o.get("x_mitre_log_source_references", []):
        component = by_stix.get(r["x_mitre_data_component_ref"])
        if component is None:
            raise ValueError(f"analytic {eid} references missing data component {r['x_mitre_data_component_ref']}")
        log_sources.append({"data_component": component["name"], "name": r["name"], "channel": r["channel"]})
    components = sorted({ls["data_component"] for ls in log_sources})
    strategy_id = external_id(strategy) if strategy else None
    text = lines(
        f"{eid} {name}",
        f"Detection strategy: {strategy_id} {strategy['name']}" if strategy else None,
        labelled("Techniques", technique_ids), labelled("Platforms", platforms),
        labelled("Data components", components), desc,
        *(f"Log source: {ls['data_component']} / {ls['name']} / {ls['channel']}" for ls in log_sources))
    return {"doc_id": f"analytic:{eid}", "type": "analytic", "id": eid, "name": name, "description": desc,
            "url": attack_url(o), "platforms": platforms, "detection_strategy": strategy_id,
            "technique_ids": technique_ids, "data_components": components, "log_sources": log_sources,
            "link_status": link_status, "text": text}


def kev_document(v: dict[str, Any]) -> dict[str, Any]:
    doc = {"id": v["cveID"], "vendor_project": v["vendorProject"], "product": v["product"],
           "vulnerability_name": v["vulnerabilityName"], "date_added": v["dateAdded"],
           "short_description": v["shortDescription"], "required_action": v["requiredAction"],
           "due_date": v["dueDate"], "known_ransomware_campaign_use": v["knownRansomwareCampaignUse"],
           "notes": v["notes"], "cwes": v["cwes"]}
    text = lines(f"{v['cveID']} {v['vulnerabilityName']}", f"Vendor: {v['vendorProject']}; product: {v['product']}",
                 v["shortDescription"], labelled("Weaknesses", v["cwes"]),
                 f"Known ransomware campaign use: {v['knownRansomwareCampaignUse']}",
                 f"Date added: {v['dateAdded']}", f"Required action: {v['requiredAction']}",
                 f"Notes: {v['notes']}" if v["notes"] else None)
    return {**doc, "doc_id": f"kev:{v['cveID']}", "type": "kev", "text": text}


def nvd_document(record: dict[str, Any], kev_ids: set[str]) -> dict[str, Any]:
    c = record["cve"]
    desc = next((d["value"] for d in c["descriptions"] if d["lang"] == "en"), None)
    if desc is None:
        raise ValueError(f"{c['id']} has no English description")
    cwes = sorted({d["value"] for w in c.get("weaknesses", []) for d in w["description"]
                   if d["value"].startswith("CWE-")})
    v31 = c.get("metrics", {}).get("cvssMetricV31", [])
    m = next((x for x in v31 if x["type"] == "Primary"), v31[0] if v31 else None)
    cvss = ({"base_score": m["cvssData"]["baseScore"], "base_severity": m["cvssData"]["baseSeverity"],
             "vector": m["cvssData"]["vectorString"]} if m else None)
    text = lines(f"{c['id']}", desc, labelled("Weaknesses", cwes),
                 f"CVSS 3.1: {cvss['base_score']} {cvss['base_severity']} {cvss['vector']}" if cvss else None,
                 f"Published: {c['published']}")
    return {"doc_id": f"nvd:{c['id']}", "type": "nvd", "id": c["id"], "description": desc,
            "published": c["published"], "last_modified": c["lastModified"], "vuln_status": c["vulnStatus"],
            "cwes": cwes, "cvss_v31": cvss, "in_kev_snapshot": c["id"] in kev_ids, "text": text}


def build(bundle: dict[str, Any], kev: dict[str, Any], nvd: list[dict[str, Any]]
          ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (documents, relationships), each sorted, from the three parsed inputs."""
    table = IdTable.from_bundle(bundle)
    live = {sid: o for sid, o in table.by_stix.items() if o["type"] != "relationship" and status(o) == "live"}
    tactic_names = {o["x_mitre_shortname"]: o["name"] for o in live.values() if o["type"] == "x-mitre-tactic"}
    technique_names = {external_id(o): o["name"] for o in live.values() if o["type"] == "attack-pattern"}

    relationships, detects = [], defaultdict(list)
    for o in table.by_stix.values():
        if o["type"] != "relationship" or o["relationship_type"] == "revoked-by" or status(o) != "live":
            continue
        src, tgt = live.get(o["source_ref"]), live.get(o["target_ref"])
        if src is None or tgt is None:
            continue
        relationships.append({"type": o["relationship_type"], "source_id": external_id(src),
                              "target_id": external_id(tgt), "description": o.get("description", "")})
        if o["relationship_type"] == "detects":
            detects[src["id"]].append(external_id(tgt))

    strategy_of = {a: s for s in live.values() if s["type"] == "x-mitre-detection-strategy"
                   for a in s["x_mitre_analytic_refs"]}
    # Referenced by any strategy, live or not: separates analytics orphaned by a deprecation from never-linked ones.
    referenced = {a for s in table.by_stix.values() if s["type"] == "x-mitre-detection-strategy"
                  for a in s.get("x_mitre_analytic_refs", [])}
    docs = []
    for o in live.values():
        if o["type"] == "x-mitre-analytic":
            s = strategy_of.get(o["id"])
            link = "linked" if s else "strategy_deprecated" if o["id"] in referenced else "unreferenced"
            docs.append(analytic_document(o, s, sorted(detects[s["id"]]) if s else [], table.by_stix, link))
        elif (d := attack_document(o, tactic_names, technique_names)) is not None:
            docs.append(d)
    kev_ids = {v["cveID"] for v in kev["vulnerabilities"]}
    docs += [kev_document(v) for v in kev["vulnerabilities"]]
    docs += [nvd_document(r, kev_ids) for r in nvd]

    ids = [d["doc_id"] for d in docs]
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate doc_id in built documents")
    docs.sort(key=lambda d: d["doc_id"])
    relationships.sort(key=lambda r: (r["type"], r["source_id"], r["target_id"], r["description"]))
    return docs, relationships


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for r in records:
            f.write(json.dumps(r, sort_keys=True, ensure_ascii=False) + "\n")
