"""Extract ATT&CK, CVE and CWE ids from text: a regex proposes candidates, known-id sets validate them."""

import re
from collections.abc import Set

from mnemosyne.ingest.ids import IdTable

# Case-sensitive on purpose: lowercase forms such as "t1059" are not treated as ids.
CANDIDATE_RE = re.compile(
    r"\b(?:T\d{4}(?:\.\d{3})?|TA\d{4}|[GSMC]\d{4}|DS\d{4}|DC\d{4}|DET\d{4}|AN\d{4}|CVE-\d{4}-\d{4,7}|CWE-\d+)\b"
)
# A match followed by ".<digit>" is a truncated piece of a malformed id such as "T9999.1".
MALFORMED_TAIL = re.compile(r"\.\d")
# A technique id followed by "/<digit>" is the parent part of a sub-technique URL path such as
# ".../techniques/T9999/001"; other ids followed by "/<digit>", such as "CWE-9990/91", are kept.
TECHNIQUE_RE = re.compile(r"T\d{4}")
URL_PATH_TAIL = re.compile(r"/\d")


def extract_ids(text: str, table: IdTable, kev_ids: Set[str], cwe_ids: Set[str]) -> list[str]:
    """Sorted unique ids in `text` that the id table, the KEV cveID set or the CWE set knows."""
    found = set()
    for m in CANDIDATE_RE.finditer(text):
        cand = m.group()
        if MALFORMED_TAIL.match(text, m.end()):
            continue
        if TECHNIQUE_RE.fullmatch(cand) and URL_PATH_TAIL.match(text, m.end()):
            continue
        if cand.startswith("CVE-"):
            ok = cand in kev_ids
        elif cand.startswith("CWE-"):
            ok = cand in cwe_ids
        else:
            ok = table.lookup(cand)["status"] != "unknown"
        if ok:
            found.add(cand)
    return sorted(found)



def candidate_ids(text: str) -> list[str]:
    """Ids the candidate pattern finds in `text`, known or not, in order of first appearance without duplicates.

    Applies the same malformed-tail and URL-path skips as extract_ids, so it returns everything extract_ids would.
    """
    found = {}
    for m in CANDIDATE_RE.finditer(text):
        cand = m.group()
        if MALFORMED_TAIL.match(text, m.end()):
            continue
        if TECHNIQUE_RE.fullmatch(cand) and URL_PATH_TAIL.match(text, m.end()):
            continue
        found[cand] = None
    return list(found)
