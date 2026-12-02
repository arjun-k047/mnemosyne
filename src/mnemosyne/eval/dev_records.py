"""Typed dev records for cited generation: one record per dev row, carrying its query, its gold documents and the
fields scoring.score reads.

Rows come only through retrieval_run.read_dev, so the allowlist and sha256 checks apply. Query and gold documents
are taken from retrieval_run's own row mapping, so they match load() row for row. Type 6 rows carry no scoring
fields; they score as an exact id answer whose gold is the row id. group is retrieval_run's group; stratum is set
on type 6 rows only. band is None unless the row mapping supplies one, which it does not: load() adds the band
afterwards from the type 6 margins.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from mnemosyne.eval.golden import EXPECTED, TYPE6_TEMPLATE, read_jsonl, verify_index
from mnemosyne.eval.retrieval_run import DEV, INDEX, TYPE6, _row, read_dev, recorded_sha256


@dataclass(frozen=True)
class DevRecord:
    key: str
    type: int
    query: str
    gold_doc_ids: tuple[str, ...]
    expected_behavior: str
    template_id: str
    answer_type: str
    gold: Any
    enumeration: bool
    group: str
    stratum: str | None = None
    band: str | None = None


def load_records(paths: Iterable[Path] = (DEV, TYPE6), allowed: dict[Path, str] | None = None,
                 index_dir: Path = INDEX) -> list[DevRecord]:
    """One record per row of each file, in file order. allowed defaults to recorded_sha256(); every file passes
    read_dev before the index is read."""
    allowed = recorded_sha256() if allowed is None else allowed
    files = [read_dev(p, allowed) for p in paths]
    verify_index(index_dir, EXPECTED)
    attack = {d["id"]: d for d in read_jsonl(index_dir / "documents.jsonl")
              if d["type"] in ("technique", "sub-technique")}
    out = []
    for r in (r for rs in files for r in rs):
        base = _row(r, attack)
        fields = (r["expected_behavior"], r["template_id"], r["answer_type"], r["gold"], r["enumeration"]) \
            if "question" in r else ("answer", TYPE6_TEMPLATE, "string", r["id"], False)
        out.append(DevRecord(base["key"], base["type"], base["query"], tuple(base["gold"]), *fields,
                             group=base["group"], stratum=base.get("stratum"), band=base.get("band")))
    return out


def scoring_input(record: DevRecord) -> dict[str, Any]:
    """The record fields scoring.score reads, as the mapping it takes."""
    return {"expected_behavior": record.expected_behavior, "gold": record.gold, "template_id": record.template_id,
            "answer_type": record.answer_type}
