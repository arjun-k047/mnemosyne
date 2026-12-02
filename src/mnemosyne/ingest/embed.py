"""Document and query embeddings for dense retrieval.

Documents are embedded as their `text` field verbatim, in file order, with no prompt. Queries get the model's
retrieval prompt. Raw model output is cast to float32 and L2-normalised here, whatever the model's own modules
do, so stored rows compare by dot product and both models are treated the same way.
"""

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from huggingface_hub import try_to_load_from_cache

from mnemosyne.ingest.documents import sha256_file


@dataclass(frozen=True)
class Spec:
    slug: str
    model_id: str
    dtype: str
    attn_implementation: str | None
    pooling: str
    max_length: int
    padding_side: str


SPECS: dict[str, Spec] = {
    # fp32: on the GTX 1650 the fp16 GEMM path measured about five times slower than fp32 (8 Nov 2026 probe)
    # and the GPU has no bf16. The tokenizer defaults to right padding, so left is set explicitly.
    "qwen3": Spec("qwen3", "Qwen/Qwen3-Embedding-0.6B", "float32", "sdpa", "lasttoken", 1024, "left"),
    # None keeps the transformers default attention; the sidecar records what was used.
    "bge": Spec("bge", "BAAI/bge-small-en-v1.5", "float32", None, "cls", 512, "right"),
}
# fp32 Qwen3 on the 16 longest documents in one batch left 99 MiB free with an allocator retry on the GTX 1650;
# a batch of 8 ran clean at a 2,738 MiB peak.
DEFAULT_BATCH_SIZE = {"qwen3": 8, "bge": 16}


def batch_size_for(slug: str, requested: int | None = None) -> int:
    """requested when given, else the model's default; raises ValueError on a size below 1."""
    size = DEFAULT_BATCH_SIZE[slug] if requested is None else requested
    if size < 1:
        raise ValueError(f"batch size must be positive, got {size}")
    return size


BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
SIDECAR_FIELDS = (
    "command", "commit", "git_dirty", "model_id", "revision", "dtype", "attn_implementation", "pooling",
    "max_length", "padding_side", "batch_size", "document_prompt", "query_prompt", "documents_sha256",
    "doc_ids_sha256", "n_documents", "dim", "n_truncated", "non_finite", "norm_min", "norm_max", "torch",
    "transformers", "sentence_transformers", "peak_gpu_mib", "peak_rss_mib", "wall_seconds", "npy_sha256",
    "npy_bytes",
)


def read_documents(path: Path) -> tuple[list[str], list[str], dict[str, Any]]:
    """Return (doc ids, texts, hashes) in file order; the id hash is over the newline-joined id list."""
    ids, texts = [], []
    with path.open(encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            ids.append(row["doc_id"])
            texts.append(row["text"])
    return ids, texts, {"documents_sha256": sha256_file(path),
                        "doc_ids_sha256": hashlib.sha256("\n".join(ids).encode()).hexdigest(),
                        "n_documents": len(ids)}


def count_truncated(tokenizer: Any, texts: list[str], max_length: int) -> int:
    """Texts whose untruncated token count, special tokens included, exceeds max_length."""
    return sum(len(ids) > max_length for ids in tokenizer(texts)["input_ids"])


def normalise(raw: Any) -> np.ndarray:
    v = np.asarray(raw).astype(np.float32)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def query_prompt(spec: Spec) -> str:
    """The query prompt: Qwen3's from its cached sentence-transformers config, bge's documented prefix."""
    if spec.slug == "bge":
        return BGE_QUERY_PREFIX
    path = try_to_load_from_cache(spec.model_id, "config_sentence_transformers.json")
    if not isinstance(path, str):
        raise FileNotFoundError(f"config_sentence_transformers.json for {spec.model_id} is not in the cache")
    return json.loads(Path(path).read_text(encoding="utf-8"))["prompts"]["query"]


def load_model(spec: Spec, device: str = "cuda") -> Any:
    """Load from the local cache only, apply the spec, and check the pooling the model config declares."""
    import torch
    from sentence_transformers import SentenceTransformer

    kwargs: dict[str, Any] = {"dtype": getattr(torch, spec.dtype)}
    if spec.attn_implementation:
        kwargs["attn_implementation"] = spec.attn_implementation
    model = SentenceTransformer(spec.model_id, device=device, local_files_only=True, model_kwargs=kwargs)
    pooling = model[1].get_config_dict()["pooling_mode"]
    if pooling != spec.pooling:
        raise ValueError(f"{spec.model_id} pools with {pooling!r}, spec says {spec.pooling!r}")
    model.max_seq_length = spec.max_length
    model.tokenizer.padding_side = spec.padding_side
    model.prompts = {"query": query_prompt(spec), "document": ""}
    return model


def _encode(model: Any, texts: list[str], batch_size: int, prompt: str) -> np.ndarray:
    # An explicit prompt, even "", stops sentence-transformers from applying a default prompt name.
    return normalise(model.encode(texts, batch_size=batch_size, prompt=prompt, convert_to_numpy=True,
                                  normalize_embeddings=False, show_progress_bar=False))


def embed_documents(model: Any, texts: list[str], batch_size: int = 16) -> np.ndarray:
    return _encode(model, texts, batch_size, "")


def embed_queries(model: Any, texts: list[str], batch_size: int = 16) -> np.ndarray:
    return _encode(model, texts, batch_size, model.prompts["query"])


def write_outputs(out_dir: Path, stem: str, vectors: np.ndarray, meta: dict[str, Any]) -> tuple[Path, Path]:
    """Write <stem>.npy and its <stem>.json sidecar atomically. Refuses non-finite values, a row count other
    than meta["n_documents"], a missing sidecar field, or an existing final file; nothing final is written
    then."""
    non_finite = int(vectors.size - np.isfinite(vectors).sum())
    if non_finite:
        raise ValueError(f"{non_finite} non-finite values in {vectors.shape} embeddings; nothing written")
    if vectors.dtype != np.float32 or vectors.ndim != 2 or vectors.shape[0] != meta["n_documents"]:
        raise ValueError(f"expected float32 ({meta['n_documents']}, dim), got {vectors.dtype} {vectors.shape}")
    npy, js = out_dir / f"{stem}.npy", out_dir / f"{stem}.json"
    for p in (npy, js):
        if p.exists():
            raise FileExistsError(f"{p} exists; refusing to overwrite")
    tmp_npy, tmp_js = out_dir / f".{stem}.npy.tmp", out_dir / f".{stem}.json.tmp"
    try:
        with tmp_npy.open("xb") as f:
            np.save(f, vectors)
        norms = np.linalg.norm(vectors, axis=1)
        sidecar = meta | {"dim": int(vectors.shape[1]), "non_finite": non_finite,
                          "norm_min": float(norms.min()), "norm_max": float(norms.max()),
                          "npy_sha256": sha256_file(tmp_npy), "npy_bytes": tmp_npy.stat().st_size}
        missing = [k for k in SIDECAR_FIELDS if k not in sidecar]
        if missing:
            raise ValueError(f"sidecar is missing {missing}; nothing written")
        with tmp_js.open("x", encoding="utf-8") as f:
            json.dump(sidecar, f, indent=2)
            f.write("\n")
        os.replace(tmp_npy, npy)
        os.replace(tmp_js, js)
    finally:
        tmp_npy.unlink(missing_ok=True)
        tmp_js.unlink(missing_ok=True)
    return npy, js
