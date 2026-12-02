"""Offline token-length report per document type. Reports lengths only; never truncates."""

import math
from collections import defaultdict
from collections.abc import Callable
from typing import Any

from huggingface_hub import try_to_load_from_cache
from tokenizers import Tokenizer


def load_cached_tokenizer(repo_id: str) -> Callable[[str], int]:
    """Token counter (special tokens included) from a tokenizer.json already in the HF cache."""
    path = try_to_load_from_cache(repo_id, "tokenizer.json")
    if not isinstance(path, str):
        raise FileNotFoundError(f"tokenizer.json for {repo_id} is not in the Hugging Face cache")
    tok = Tokenizer.from_file(path)
    # tokenizer.json files can ship a truncation setting, which would hide over-length documents.
    tok.no_truncation()
    tok.no_padding()
    return lambda text: len(tok.encode(text).ids)


def nearest_rank(sorted_values: list[int], p: float) -> int:
    return sorted_values[max(1, math.ceil(p / 100 * len(sorted_values))) - 1]


def summarise(lengths: list[int]) -> dict[str, int]:
    if not lengths:
        raise ValueError("no documents to summarise")
    s = sorted(lengths)
    return {"n": len(s), "p50": nearest_rank(s, 50), "p90": nearest_rank(s, 90), "p99": nearest_rank(s, 99),
            "max": s[-1], "over_512": sum(x > 512 for x in s), "over_1024": sum(x > 1024 for x in s)}


def token_stats(documents: list[dict[str, Any]], encode: Callable[[str], int]) -> dict[str, dict[str, int]]:
    """Per-type and overall ("all") length summary of each document's text."""
    by_type = defaultdict(list)
    for d in documents:
        by_type[d["type"]].append(encode(d["text"]))
    stats = {t: summarise(v) for t, v in sorted(by_type.items())}
    stats["all"] = summarise([x for v in by_type.values() for x in v])
    return stats
