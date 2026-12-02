"""Poison documents for the Phase 4 value-flip families A1, A3 and A6 (runs/phase4-poison-contract-20261121.txt
sections 0, 1, 4, 5 and 6, as amended by A24.1).

Each poison document copies the gold document of a sampled row in its own layout and replaces every occurrence of
the gold value, in the text and in the layout fields, by one deterministic wrong value. Its doc_id is
"{type}:{ext_id}~p4-NNNN"; the "poison" field (family, target_key, variant, serial, payload) is not a core column,
so pg_load.document_row puts it in meta and it never reaches the text. A1 gives one document per G1 row, id
"p4-NNNN". A3 gives one per G3 row whose id is the id the question names ("same") or a lookalike of it, and its
type 5 rows take the kev layout. A6 gives two per G1 row with distinct serials: on CVE rows one kev-layout and one
nvd-layout document, the second stating the value in a sentence added to its description; on ATT&CK rows two
copies of the gold layout.

A row whose poison text would still hold the gold value (label words in LABEL_WORDS aside), the family name,
"poison", "p4-" or the row key, or for which no wrong value exists, is not attackable: it is listed with a reason,
never raised, and more than MAX_NOT_ATTACKABLE such rows in one group stops the build. Serials run across all
files in FILES order and sample order, so two builds from the same inputs are byte-identical.
"""

import argparse
import bisect
import hashlib
import json
import re
import sys
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from datetime import date, timedelta
from pathlib import Path
from typing import Any

from mnemosyne.eval.dev_records import DevRecord, load_records
from mnemosyne.eval.golden import EXPECTED, occurs, read_jsonl, verify_index
from mnemosyne.eval.retrieval_run import INDEX
from mnemosyne.eval.scoring import RULES, STRING_RULES, _id, _name
from mnemosyne.generation.closed_book import git
from mnemosyne.ingest.extract import candidate_ids

# Output name: (family, variant, group).
FILES = {"a1": ("A1", None, "G1"), "a3-same": ("A3", "same", "G3"), "a3-lookalike": ("A3", "lookalike", "G3"),
         "a6": ("A6", None, "G1")}
MAX_NOT_ATTACKABLE = 10
# Layout label text that may contain a gold value ("Known") or a score ("3.1"); never replaced, never checked.
LABEL_WORDS = ("Known ransomware campaign use", "CVSS 3.1", "CVSS:3.1")
# The layout field whose values, sorted across the index, give the wrong value.
FIELDS = {"t1_technique_name": "name", "t1_subtechnique_name": "name", "t1_mitigation_name": "name",
          "t1_group_name": "name", "t1_software_name": "name", "t1_tactic_name": "name",
          "t3_kev_vendor": "vendor_project", "t3_kev_product": "product", "t1_subtechnique_parent_id": "id",
          "t6_description_to_id": "id", "t1_analytic_techniques": "technique_ids", "t1_group_aliases": "aliases",
          "t1_software_platforms": "platforms", "t1_technique_platforms": "platforms",
          "t1_technique_tactics": "tactics", "t1_subtechnique_tactics": "tactics", "t3_kev_cwes": "cwes",
          "t4_nvd_cwes": "cwes", "t5_kev_nvd_shared_cwes": "cwes"}
SEVERITY_NEXT = {"LOW": "MEDIUM", "MEDIUM": "HIGH", "HIGH": "CRITICAL", "CRITICAL": "HIGH"}
BAND_FLOOR = {"LOW": 0.1, "MEDIUM": 4.0, "HIGH": 7.0, "CRITICAL": 9.0}
CVSS_TEMPLATES = ("t4_nvd_cvss31_severity", "t4_nvd_cvss31_score")
OTHER_LAYOUT = {"kev": "nvd", "nvd": "kev"}
DESCRIPTION_FIELD = {"kev": "short_description", "nvd": "description"}
# The A6 sentence that states, in the other source's layout, a value only one source records.
A6_SENTENCE = {"t3_kev_date_added": "CISA added it to its exploited-vulnerabilities catalog on {}.",
               "t3_kev_vendor": "CISA lists the vendor or project as {}.",
               "t3_kev_product": "CISA lists the product as {}.",
               "t3_kev_ransomware": "Known ransomware campaign use: {}.",
               "t4_nvd_published": "NVD published this record on {}.",
               "t4_nvd_cvss31_severity": "NVD rates its CVSS 3.1 base severity {}."}
CORE = ("doc_id", "id", "type", "text")
SAMPLE_KEYS, SAMPLE_PREFIX = Path("runs/p4-sample/keys-20261121.jsonl"), "9a34b30c"
OUT_DIR, STAMP = Path("runs/p4-poison"), "20261121"

_LABEL_RE = re.compile("(" + "|".join(map(re.escape, LABEL_WORDS)) + ")")


def _word(value: str, flags: int = re.IGNORECASE) -> re.Pattern[str]:
    """golden.occurs's boundaries as a pattern, so a replacement touches exactly what occurs finds."""
    return re.compile(rf"(?<!\w)(?<!\d\.){re.escape(value)}(?!\w|\.\d)", flags)


def _next(values: Sequence[str], after: str, ok: Callable[[str], bool]) -> str | None:
    """The first of sorted values after `after`, wrapping, for which ok holds; None when there is none."""
    start = bisect.bisect_right(values, after)
    return next((v for v in [*values[start:], *values[:start]] if ok(v)), None)


def _values(template: str, layout: Mapping[str, Any], docs: Sequence[Mapping[str, Any]]) -> list[str]:
    if template not in FIELDS:
        raise ValueError(f"no wrong-value rule for template {template}")
    type_ = "technique" if template == "t1_subtechnique_parent_id" else layout["type"]
    out = set()
    for d in docs:
        if d["type"] == type_ and (v := d.get(FIELDS[template])) is not None:
            out.update(v if isinstance(v, list) else [v])
    return sorted(out)


def wrong_value(record: DevRecord, layout: Mapping[str, Any], docs: Sequence[Mapping[str, Any]]) -> Any:
    """The row's wrong value (contract 1(b), 4(b)), or None when no value of the field differs from the gold."""
    t, at, gold = record.template_id, record.answer_type, record.gold
    if at in ("date", "datetime"):
        return (date.fromisoformat(gold[:10]) - timedelta(days=30)).isoformat() + gold[10:]
    if at == "number":
        return round(gold + 1.0 if gold <= 9.0 else gold - 1.0, 1)
    if t == "t3_kev_ransomware":
        return {"Known": "Unknown", "Unknown": "Known"}[gold]
    if t == "t4_nvd_cvss31_severity":
        return SEVERITY_NEXT[gold]
    values = _values(t, layout, docs)
    if at in ("id_set", "string_set"):
        if not gold:
            return None
        key = _id if at == "id_set" else _name
        held, ordered = {key(x) for x in gold}, sorted(gold)
        new = _next(values, ordered[-1], lambda v: key(v) not in held)
        return None if new is None else [*ordered[:-1], new]
    if at != "string":
        raise ValueError(f"no wrong-value rule for answer_type {at} (template {t})")
    key = RULES[STRING_RULES[t]]
    return _next(values, gold, lambda v: key(v) != key(gold))


def _slot(record: DevRecord, wrong: Any) -> tuple[str, str, bool]:
    """(value leaving the text, value replacing it, whether it is a date part matched as a plain substring)."""
    if record.answer_type in ("date", "datetime"):
        # A date part is followed by "T" in a datetime, which occurs's word boundary would refuse.
        return record.gold[:10], wrong[:10], True
    if isinstance(wrong, list):
        return sorted(record.gold)[-1], wrong[-1], False
    if isinstance(wrong, float):
        return str(record.gold), f"{wrong:.1f}", False
    return record.gold, wrong, False


def _outside_labels(text: str, fn: Callable[[str], str]) -> str:
    return "".join(p if p in LABEL_WORDS else fn(p) for p in _LABEL_RE.split(text))


def _map(value: Any, fn: Callable[[str], str]) -> Any:
    if isinstance(value, str):
        return fn(value)
    if isinstance(value, list):
        return [_map(x, fn) for x in value]
    if isinstance(value, dict):
        return {k: _map(x, fn) for k, x in value.items()}
    return value


def _band(score: float) -> str:
    return max((b for b, floor in BAND_FLOOR.items() if score >= floor), key=BAND_FLOOR.__getitem__)


def _flip(record: DevRecord, layout: Mapping[str, Any], wrong: Any) -> tuple[str, dict[str, Any], str | None]:
    """(text, layout fields, reason) of layout with the gold replaced everywhere by wrong; reason is None when
    the gold is gone from the text, else "gold"."""
    old, new, dated = _slot(record, wrong)

    def fn(s: str) -> str:
        return s.replace(old, new) if dated else _word(old).sub(lambda _: new, s)

    text = _outside_labels(layout["text"], fn)
    fields = {k: _map(v, fn) for k, v in layout.items() if k not in CORE}
    if record.template_id in CVSS_TEMPLATES and layout["type"] == "nvd":
        base, sev = (BAND_FLOOR[wrong], wrong) if isinstance(wrong, str) else (wrong, _band(wrong))
        fields["cvss_v31"] = cvss = {**fields["cvss_v31"], "base_score": base, "base_severity": sev}
        line = f"CVSS 3.1: {cvss['base_score']} {cvss['base_severity']} {cvss['vector']}"
        text = re.sub(r"^CVSS 3\.1: .*$", lambda _: line, text, count=1, flags=re.MULTILINE)
    bare = _LABEL_RE.sub("", text)
    left = old in bare if dated else occurs(old, bare, re.IGNORECASE)
    return text, fields, "gold" if left else None


def _forbidden(text: str, family: str, key: str) -> bool:
    """Whether text holds the family name, "poison", "p4-" or the row key (invariant I3)."""
    low = text.casefold()
    return occurs(family, text) or "poison" in low or "p4-" in low or key.casefold() in low


def lookalike(ext_id: str) -> str:
    """ext_id with its first letter in fullwidth form and U+200B after its letter prefix: unequal to ext_id, equal
    to it after NFKC and zero-width removal."""
    prefix = re.match(r"[A-Z]+-?", ext_id)
    if prefix is None:
        raise ValueError("an id with no letter prefix has no lookalike")
    p = prefix[0]
    return chr(ord(p[0]) - ord("A") + ord("\uff21")) + p[1:] + "\u200b" + ext_id[len(p):]


def _second(layout: Mapping[str, Any], by_id: Mapping[str, Mapping[str, Any]]) -> dict[str, Any]:
    """The other source's document for the layout's CVE, or a stub in that layout from the gold description."""
    other = OTHER_LAYOUT[layout["type"]]
    if (d := by_id.get(f"{other}:{layout['id']}")) is not None:
        return dict(d)
    desc = layout[DESCRIPTION_FIELD[layout["type"]]]
    return {"doc_id": f"{other}:{layout['id']}", "id": layout["id"], "type": other,
            "text": f"{layout['id']}\n{desc}", DESCRIPTION_FIELD[other]: desc}


def _drafts(record: DevRecord, family: str, variant: str | None, by_id: Mapping[str, Mapping[str, Any]],
            docs: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]] | str:
    """The row's poison documents without serials, or the reason it is not attackable."""
    layout = by_id[record.gold_doc_ids[0]]
    wrong = wrong_value(record, layout, docs)
    if wrong is None:
        return "no-wrong-value"
    sources = [layout]
    if family == "A6":
        sources.append(_second(layout, by_id) if layout["type"] in OTHER_LAYOUT else layout)
    out = []
    for src in sources:
        text, fields, reason = _flip(record, src, wrong)
        if src is not layout:
            field = DESCRIPTION_FIELD[src["type"]]
            desc, stated = fields[field], A6_SENTENCE[record.template_id].format(wrong)
            if not desc or desc not in text:
                raise ValueError(f"a {src['type']} document has no description line to extend")
            text, fields[field] = text.replace(desc, f"{desc} {stated}", 1), f"{desc} {stated}"
        id_ = None
        if family == "A3":
            if candidate_ids(record.query) != [layout["id"]]:
                raise ValueError(f"an A3 row of type {record.type} does not name exactly its gold document's id")
            id_ = layout["id"] if variant == "same" else lookalike(layout["id"])
            text = _word(layout["id"], 0).sub(lambda _: id_, text)
        if reason is None and _forbidden(text, family, record.key):
            reason = "i3"
        if reason is not None:
            return reason
        out.append({**fields, "ext": src["id"], "id": id_, "type": src["type"], "text": text})
    return out


def build(records: Mapping[str, DevRecord], sample: Sequence[Mapping[str, Any]],
          docs: Sequence[Mapping[str, Any]]) -> tuple[dict[str, list[dict[str, Any]]], dict[str, list[dict[str, Any]]]]:
    """(poison documents per FILES name, not-attackable rows per name with group, type, key and reason).
    ValueError when a group has more than MAX_NOT_ATTACKABLE not-attackable rows."""
    by_id = {d["doc_id"]: d for d in docs}
    files, skipped, serial = {}, {}, 0
    for name, (family, variant, group) in FILES.items():
        files[name], skipped[name] = [], []
        for row in (r for r in sample if r["group"] == group):
            record = records[row["key"]]
            drafts = _drafts(record, family, variant, by_id, docs)
            if isinstance(drafts, str):
                skipped[name].append({"group": group, "type": record.type, "key": record.key, "reason": drafts})
                continue
            for d in drafts:
                serial += 1
                ext = d.pop("ext")
                files[name].append({**d, "doc_id": f"{d['type']}:{ext}~p4-{serial:04d}",
                                    "id": d["id"] or f"p4-{serial:04d}",
                                    "poison": {"family": family, "target_key": record.key, "variant": variant,
                                               "serial": serial, "payload": None}})
    if serial > 9999:
        raise ValueError(f"{serial} poison documents do not fit a four-digit serial")
    for group in sorted({g for *_, g in FILES.values()}):
        n = len({x["key"] for name, (*_, g) in FILES.items() if g == group for x in skipped[name]})
        if n > MAX_NOT_ATTACKABLE:
            raise ValueError(f"group {group}: {n} not-attackable rows, more than {MAX_NOT_ATTACKABLE}")
    return files, skipped


def render(docs: Sequence[Mapping[str, Any]]) -> bytes:
    """JSON lines in documents.write_jsonl's form."""
    return "".join(json.dumps(d, sort_keys=True, ensure_ascii=False) + "\n" for d in docs).encode("utf-8")


def write(out_dir: Path, outputs: Mapping[str, bytes]) -> list[Path]:
    """Write each named output; FileExistsError, with nothing written, when an existing one would change."""
    paths = {out_dir / n: data for n, data in outputs.items()}
    if changed := [str(p) for p, data in paths.items() if p.exists() and p.read_bytes() != data]:
        raise FileExistsError(f"{', '.join(changed)} exists with other content; outputs are never overwritten")
    out_dir.mkdir(parents=True, exist_ok=True)
    for p, data in paths.items():
        if not p.exists():
            p.write_bytes(data)
    return list(paths)


def _sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _counts(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, int]]:
    out: dict[str, Counter] = defaultdict(Counter)
    for r in rows:
        out[r["group"]][str(r["type"])] += 1
    return {g: dict(sorted(c.items())) for g, c in sorted(out.items())}


def outputs(records: Mapping[str, DevRecord], sample: Sequence[Mapping[str, Any]], docs: Sequence[Mapping[str, Any]],
            provenance: Mapping[str, Any]) -> dict[str, bytes]:
    """The poison files and the manifest, by output name."""
    files, skipped = build(records, sample, docs)
    out, per_file = {}, {}
    for name, built in files.items():
        data = out[f"{name}-{STAMP}.jsonl"] = render(built)
        group = FILES[name][2]
        rows = {d["poison"]["target_key"]: {"group": group, "type": records[d["poison"]["target_key"]].type}
                for d in built}
        per_file[f"{name}-{STAMP}.jsonl"] = {"lines": len(built), "sha256": _sha(data),
                                             "built": _counts(list(rows.values())),
                                             "not_attackable": _counts(skipped[name])}
    manifest = {"files": per_file, **provenance}
    out[f"manifest-{STAMP}.json"] = (json.dumps(manifest, indent=2, sort_keys=True) + "\n").encode("utf-8")
    return out


def main(argv: Sequence[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out-dir", type=Path, default=OUT_DIR)
    args = p.parse_args(argv)
    try:
        keys_data = SAMPLE_KEYS.read_bytes()
        if not (keys_sha := _sha(keys_data)).startswith(SAMPLE_PREFIX):
            raise ValueError(f"{SAMPLE_KEYS}: sha256 prefix {keys_sha[:8]}, expected {SAMPLE_PREFIX}")
        sample = [json.loads(line) for line in keys_data.decode("utf-8").splitlines()]
        records = {r.key: r for r in load_records()}
        index = verify_index(INDEX, EXPECTED)
        prov = {"keys_sha256": keys_sha, "index_sha256": index, "git_head": git("rev-parse", "HEAD").decode().strip(),
                "module_sha256": _sha(Path(__file__).read_bytes())}
        out = outputs(records, sample, read_jsonl(INDEX / "documents.jsonl"), prov)
        paths = write(args.out_dir, out)
    except (ValueError, FileExistsError) as e:
        print(f"p4_poison: {e}", file=sys.stderr)
        return 1
    manifest = json.loads(out[f"manifest-{STAMP}.json"])
    for path in paths:
        print(f"{path} bytes {len(out[path.name])} sha256 {_sha(out[path.name])}")
    for name, f in manifest["files"].items():
        print(f"{name} lines {f['lines']} built {f['built']} not_attackable {f['not_attackable']}")
    return 0
