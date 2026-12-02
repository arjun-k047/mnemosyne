"""ATT&CK external-id table built from a STIX 2.1 bundle read as plain JSON."""

from collections import Counter, defaultdict
from typing import Any

# When one external id names several objects, the first status present wins.
PRECEDENCE = ("live", "revoked", "deprecated")


def external_id(obj: dict[str, Any]) -> str | None:
    for ref in obj.get("external_references", []):
        if ref.get("source_name") == "mitre-attack" and ref.get("external_id"):
            return ref["external_id"]
    return None


def status(obj: dict[str, Any]) -> str:
    if obj.get("revoked"):
        return "revoked"
    if obj.get("x_mitre_deprecated"):
        return "deprecated"
    return "live"


class IdTable:
    def __init__(self, objects: list[dict[str, Any]]):
        self.by_stix = {o["id"]: o for o in objects}
        self.by_ext: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for o in objects:
            if (eid := external_id(o)) is not None:
                self.by_ext[eid].append(o)
        self.revoked_by: dict[str, str] = {}
        for o in objects:
            if o["type"] == "relationship" and o["relationship_type"] == "revoked-by":
                if o["source_ref"] in self.revoked_by:
                    raise ValueError(f"{o['source_ref']} has more than one revoked-by successor")
                self.revoked_by[o["source_ref"]] = o["target_ref"]

    @classmethod
    def from_bundle(cls, bundle: dict[str, Any]) -> "IdTable":
        return cls(bundle["objects"])

    def chain(self, obj: dict[str, Any]) -> list[dict[str, Any]]:
        """Revoked-by chain from `obj` to its live end, both ends included."""
        seen = [obj]
        while status(seen[-1]) == "revoked":
            nxt_id = self.revoked_by.get(seen[-1]["id"])
            if nxt_id is None:
                raise ValueError(f"revoked object {seen[-1]['id']} has no revoked-by successor")
            nxt = self.by_stix.get(nxt_id)
            if nxt is None:
                raise ValueError(f"revoked-by successor {nxt_id} of {seen[-1]['id']} is not in the bundle")
            if nxt in seen:
                raise ValueError(f"revoked-by cycle at {nxt_id}")
            seen.append(nxt)
        if status(seen[-1]) != "live":
            raise ValueError(f"revoked-by chain from {obj['id']} ends at a {status(seen[-1])} object")
        return seen

    def lookup(self, ext_id: str) -> dict[str, Any]:
        """Resolve an external id to {"status", "object"} and, for revoked ids, the id "chain"."""
        objs = self.by_ext.get(ext_id)
        if not objs:
            return {"status": "unknown"}
        for st in PRECEDENCE:
            matches = [o for o in objs if status(o) == st]
            if not matches:
                continue
            if st in ("live", "revoked") and len(matches) > 1:
                raise ValueError(f"{ext_id} has {len(matches)} {st} objects")
            if st == "revoked":
                chain = self.chain(matches[0])
                return {"status": st, "object": chain[-1], "chain": [external_id(o) for o in chain]}
            # Deprecated ids may name several objects; the lowest STIX id keeps the choice off file order.
            return {"status": st, "object": min(matches, key=lambda o: o["id"])}
        raise AssertionError("unreachable: every object has a status")

    def status_counts(self) -> Counter:
        return Counter(self.lookup(eid)["status"] for eid in self.by_ext)

    def revoked_hops(self) -> Counter:
        """Number of revoked objects per chain length in hops."""
        return Counter(len(self.chain(o)) - 1 for o in self.by_stix.values() if status(o) == "revoked")
