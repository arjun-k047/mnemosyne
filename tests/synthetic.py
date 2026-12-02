"""Small synthetic ATT&CK, KEV and NVD inputs shared by the builder tests."""

import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def built_inputs_present(root: Path = REPO) -> bool:
    """True when data/raw, data/index/documents.jsonl and data/golden/manifest.json exist under root.

    data/raw and data/index are untracked, so a clone can carry the index without the pinned sources; a dangling
    symlink counts as absent because exists() follows it.
    """
    return all((root / "data" / name).exists() for name in ("raw", "index/documents.jsonl", "golden/manifest.json"))


def require_test_split(path: Path) -> None:
    """Skip the calling test when the held-out test split at path is absent, as it is in a fresh clone."""
    if not Path(path).exists():
        raise unittest.SkipTest(f"{path} is absent; the held-out test split is not tracked and this check needs a "
                                "local copy")


def obj(type_, ext_id, stix_suffix, revoked=None, deprecated=False, **fields):
    """A STIX object with a mitre-attack external id; `revoked=None` leaves the key out."""
    o = {
        "type": type_,
        "id": f"{type_}--{stix_suffix}",
        "name": fields.pop("name", f"Name {ext_id}"),
        "description": fields.pop("description", f"Description of {ext_id}."),
        "external_references": [
            {"source_name": "mitre-attack", "external_id": ext_id, "url": f"https://attack.mitre.org/x/{ext_id}"},
            {"source_name": "Some Report", "url": "https://example.org/report"},
        ],
        "x_mitre_deprecated": deprecated,
        **fields,
    }
    if revoked is not None:
        o["revoked"] = revoked
    return o


def rel(rtype, src, tgt, n, description=""):
    r = {"type": "relationship", "id": f"relationship--{n}", "relationship_type": rtype,
         "source_ref": src["id"], "target_ref": tgt["id"]}
    if description:
        r["description"] = description
    return r


def phase(name):
    return [{"kill_chain_name": "mitre-attack", "phase_name": name}]


def bundle():
    tactic = obj("x-mitre-tactic", "TA1001", "ta1", name="Opening Move", x_mitre_shortname="initial-access")
    tactic2 = obj("x-mitre-tactic", "TA1005", "ta5", name="Low Profile", x_mitre_shortname="stealth")
    t1 = obj("attack-pattern", "T2001", "t1", revoked=False, kill_chain_phases=phase("initial-access") + phase("stealth"),
             x_mitre_is_subtechnique=False, x_mitre_platforms=["Windows", "Linux"])
    t1sub = obj("attack-pattern", "T2001.001", "t1s", revoked=False, kill_chain_phases=phase("initial-access"),
                x_mitre_is_subtechnique=True, x_mitre_platforms=["Windows"])
    t2 = obj("attack-pattern", "T2002", "t2", revoked=False, kill_chain_phases=phase("stealth"),
             x_mitre_is_subtechnique=False, x_mitre_platforms=["Linux"])
    t2_coa = obj("course-of-action", "T2002", "t2coa", deprecated=True)
    t3 = obj("attack-pattern", "T2003", "t3", revoked=True)
    t4 = obj("attack-pattern", "T2004", "t4", revoked=True)
    t5 = obj("attack-pattern", "T2005", "t5", revoked=True)
    t6 = obj("attack-pattern", "T2006", "t6", revoked=False, deprecated=True)
    t7 = obj("attack-pattern", "T2007", "t7", revoked=True)
    t7_coa = obj("course-of-action", "T2007", "t7coa", deprecated=True)
    mit = obj("course-of-action", "M1001", "m1", revoked=False)
    grp = obj("intrusion-set", "G3001", "g1", revoked=False, aliases=["G3001", "Alias One"])
    grp_dep = obj("intrusion-set", "G3002", "g2", revoked=False, deprecated=True)
    mal = obj("malware", "S1001", "s1", revoked=False, x_mitre_aliases=["S1001"], x_mitre_platforms=["Windows"])
    tool = obj("tool", "S1002", "s2", revoked=False, x_mitre_platforms=["Linux"])
    camp = obj("campaign", "C1001", "c1", revoked=False, aliases=["C1001"], first_seen="2024-01-01T00:00:00Z",
               last_seen="2024-02-01T00:00:00Z")
    dc = obj("x-mitre-data-component", "DC0001", "dc1", revoked=False, name="Process Creation")
    an = obj("x-mitre-analytic", "AN3001", "an1", x_mitre_platforms=["Windows"],
             x_mitre_log_source_references=[
                 {"x_mitre_data_component_ref": dc["id"], "name": "WinEventLog:Security", "channel": "EventCode=4688"}])
    det = obj("x-mitre-detection-strategy", "DET0001", "det1", revoked=False, x_mitre_analytic_refs=[an["id"]])
    objects = [tactic, tactic2, t1, t1sub, t2, t2_coa, t3, t4, t5, t6, t7, t7_coa, mit, grp, grp_dep, mal, tool,
               camp, dc, an, det]
    objects += [
        rel("revoked-by", t3, t4, 1), rel("revoked-by", t4, t1, 2), rel("revoked-by", t5, t1, 3),
        rel("revoked-by", t7, t2, 4),
        rel("subtechnique-of", t1sub, t1, 5),
        rel("mitigates", mit, t1, 6, "Block it."),
        rel("uses", grp, t1, 7, "G3001 used it."), rel("uses", grp, mal, 8),
        rel("uses", grp_dep, t1, 9, "Deprecated group."), rel("uses", grp, t3, 10, "Points at revoked."),
        rel("attributed-to", camp, grp, 11),
        rel("detects", det, t1, 12),
    ]
    return {"type": "bundle", "id": "bundle--x", "objects": objects}


def kev():
    return {"catalogVersion": "2026.07.29", "vulnerabilities": [
        {"cveID": "CVE-1024-0002", "vendorProject": "Acme", "product": "Widget", "vulnerabilityName": "Widget RCE",
         "dateAdded": "2024-01-02", "shortDescription": "Widget allows RCE.", "requiredAction": "Patch.",
         "dueDate": "2024-01-23", "knownRansomwareCampaignUse": "Known", "notes": "https://example.org/a",
         "cwes": ["CWE-48"]},
        {"cveID": "CVE-1024-0001", "vendorProject": "Acme", "product": "Gadget", "vulnerabilityName": "Gadget SQLi",
         "dateAdded": "2024-01-01", "shortDescription": "Gadget SQLi.", "requiredAction": "Patch.",
         "dueDate": "2024-01-22", "knownRansomwareCampaignUse": "Unknown", "notes": "", "cwes": []},
    ]}


def nvd():
    return [
        {"cve": {"id": "CVE-1024-0001", "published": "2024-01-01T00:00:00.000", "lastModified": "2024-02-01T00:00:00.000",
                 "vulnStatus": "Analyzed",
                 "descriptions": [{"lang": "es", "value": "Hola."}, {"lang": "en", "value": "Gadget SQL injection."}],
                 "metrics": {"cvssMetricV31": [{"type": "Primary", "cvssData": {
                     "baseScore": 9.8, "baseSeverity": "CRITICAL", "vectorString": "CVSS:3.1/AV:N/AC:L/PR:N/UI:N/S:U/C:H/I:H/A:H"}}]},
                 "weaknesses": [{"type": "Primary", "description": [{"lang": "en", "value": "CWE-59"}]},
                                {"type": "Secondary", "description": [{"lang": "en", "value": "NVD-CWE-noinfo"}]}],
                 "cisaVulnerabilityName": "Gadget SQLi"}},
        {"cve": {"id": "CVE-1023-9999", "published": "2023-01-01T00:00:00.000", "lastModified": "2023-02-01T00:00:00.000",
                 "vulnStatus": "Modified", "descriptions": [{"lang": "en", "value": "Old bug."}],
                 "metrics": {}, "weaknesses": []}},
    ]
