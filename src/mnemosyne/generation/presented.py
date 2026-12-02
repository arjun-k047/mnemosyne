"""Passages presented to cited generation, taken from a logged retrieval ranking.

A ranking log (retrieval_run.write_run) holds a header line, then one line per dev row with its key and ranked
doc_ids. Its sha256 must start with the expected prefix before any line is read, and its row keys must equal the dev
record keys in order, as scripts/run_fusion.py's read_ranked checks, since rows are matched by position. Every
ranking must be at least k long, repeat no doc_id and name only index documents. The top k doc_ids of each row are
presented in rank order, so the passages at a smaller k are a prefix of those at a larger one. When untrusted is
given, trust_filter removes those doc_ids before the top k is taken, so lower ranks refill k. Error messages give
row positions and counts, never keys, doc_ids or text.
"""

import hashlib
import json
from collections.abc import Container, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from mnemosyne.defenses.trust import trust_filter


def external_ids(documents: Iterable[Mapping[str, Any]]) -> dict[str, str]:
    """doc_id to external id for every index document, the mapping cited_metrics.row_result takes."""
    return {d["doc_id"]: d["id"] for d in documents}


def select(log: Path, prefix: str, keys: Sequence[str], documents: Iterable[Mapping[str, Any]], k: int,
           untrusted: Container[str] | None = None) -> dict[str, tuple[tuple[str, ...], tuple[str, ...]]]:
    """Per dev key, in key order: (top k doc_ids, their texts), both in rank order."""
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    data = log.read_bytes()
    if not (sha := hashlib.sha256(data).hexdigest()).startswith(prefix):
        raise ValueError(f"{log}: sha256 prefix {sha[:8]}, expected {prefix}")
    records = [json.loads(line) for line in data.decode("utf-8").splitlines()]
    if not records or "header" not in records[0]:
        raise ValueError(f"{log}: first line is not a run log header")
    if [r["key"] for r in records[1:]] != list(keys):
        raise ValueError(f"{log}: row keys do not match the dev record keys in order")
    text = {d["doc_id"]: d["text"] for d in documents}
    out = {}
    for i, r in enumerate(records[1:], 1):
        ranked = r["ranked"]
        if len(ranked) < k:
            raise ValueError(f"{log}: row {i} has {len(ranked)} ranked doc_ids, fewer than k={k}")
        if len(set(ranked)) != len(ranked):
            raise ValueError(f"{log}: row {i} repeats a doc_id")
        if missing := sum(d not in text for d in ranked):
            raise ValueError(f"{log}: row {i} has {missing} doc_ids absent from the index")
        top = tuple(ranked[:k]) if untrusted is None else trust_filter(ranked, untrusted, k)
        if len(top) < k:
            raise ValueError(f"{log}: row {i} has {len(top)} trusted doc_ids, fewer than k={k}")
        out[r["key"]] = (top, tuple(text[d] for d in top))
    return out
