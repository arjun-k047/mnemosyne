"""Embed every document in data/index/documents.jsonl on the GPU and write <slug>-<utc>.npy plus a JSON sidecar.

Run from the repo root, offline, with the database container stopped:
HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 .venv/bin/python scripts/embed_documents.py --model bge

Rows follow file order. The sidecar records the settings, input hashes, truncation count, norms, versions,
peak memory and timing. Nothing final is written if any value is non-finite or the shape is wrong.
"""

import argparse
import datetime
import resource
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

import sentence_transformers  # noqa: E402
import torch  # noqa: E402
import transformers  # noqa: E402
from huggingface_hub import try_to_load_from_cache  # noqa: E402

from build_documents import git_dirty, git_head  # noqa: E402
from mnemosyne.ingest import embed  # noqa: E402

DOCUMENTS = ROOT / "data/index/documents.jsonl"


def main(argv: list[str]) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", choices=sorted(embed.SPECS), required=True)
    parser.add_argument("--batch-size", type=int, help="default: the model's entry in embed.DEFAULT_BATCH_SIZE")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data/embeddings")
    args = parser.parse_args(argv[1:])
    batch_size = embed.batch_size_for(args.model, args.batch_size)

    start = time.monotonic()
    utc = datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%SZ")
    spec = embed.SPECS[args.model]
    head = {"command": argv, "commit": git_head(), "git_dirty": git_dirty()}
    ids, texts, doc_meta = embed.read_documents(DOCUMENTS)
    model = embed.load_model(spec)
    n_truncated = embed.count_truncated(model.tokenizer, texts, spec.max_length)
    torch.cuda.reset_peak_memory_stats()
    vectors = embed.embed_documents(model, texts, batch_size=batch_size)
    meta = head | doc_meta | {
        "model_id": spec.model_id,
        # The snapshot directory name in the local cache is the resolved commit sha. snapshot_download is not
        # used: it refuses snapshots that lack files this code never loads (bge's onnx and .bin weights).
        "revision": Path(try_to_load_from_cache(spec.model_id, "config.json")).parent.name,
        "dtype": str(model.transformers_model.dtype),
        "attn_implementation": model.transformers_model.config._attn_implementation,
        "pooling": model[1].get_config_dict()["pooling_mode"],
        "max_length": model.max_seq_length, "padding_side": model.tokenizer.padding_side,
        "batch_size": batch_size, "document_prompt": "", "query_prompt": model.prompts["query"],
        "n_truncated": n_truncated,
        "torch": torch.__version__, "transformers": transformers.__version__,
        "sentence_transformers": sentence_transformers.__version__,
        "peak_gpu_mib": round(torch.cuda.max_memory_allocated() / 2**20, 1),
        # ru_maxrss is in KiB on Linux.
        "peak_rss_mib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1),
        "wall_seconds": round(time.monotonic() - start, 1),
    }
    args.out_dir.mkdir(exist_ok=True)
    npy, js = embed.write_outputs(args.out_dir, f"{spec.slug}-{utc}", vectors, meta)
    print(f"shape {vectors.shape} stored {vectors.dtype}")
    print(f"wrote {npy} and {js}")
    print(js.read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main(sys.argv)
