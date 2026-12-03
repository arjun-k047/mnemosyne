# Mnemosyne

Mnemosyne is a retrieval-augmented question-answering pipeline over public security knowledge (MITRE ATT&CK, the CISA KEV catalogue of exploited flaws and a bounded slice of NVD). It includes a corpus-poisoning harness and code-side defenses, and it is evaluated on a development question set.

## Status and limits

Ingest, retrieval, cited generation, the poisoning harness and the defenses are built and have been run on the development split only, with one generator model and one prompt. No held-out test run has been made, so the results describe this development setup and are not a benchmark claim. The golden question set is built by `scripts/build_golden_set.py` from pinned public sources and is not shipped in this repository. The library code and the per-reply success checks are included, while the experiment launchers and the aggregation code behind the reported figures are not.

## Architecture

Library code lives in `src/mnemosyne/`, one subpackage per stage:

| Subpackage | Purpose |
|---|---|
| `ingest` | Documents, embeddings, id extraction, Postgres loads, token report |
| `retrieval` | BM25, dense, exact-id pin, reciprocal rank fusion |
| `generation` | Cited prompt, cited-answer parsing, Gemini runs, presented passages |
| `defenses` | Datamarking, id grounding, defended prompts, sanitiser, trust-tier filter |
| `attacks` | Poison documents, sample draw, scratch index copies, success checks |
| `eval` | Scoring, closed-book and cited analysis, retrieval metrics, golden-set builder |

Command-line entry points are in `scripts/`. The Postgres image (Postgres 17 with pgvector and pg_textsearch) is defined in `infra/postgres/`.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/pipeline-dark.svg">
  <img alt="Pipeline from pinned sources through documents, Postgres, retrieval and cited generation to evaluation" src="docs/img/pipeline.svg">
</picture>

## Pipeline and quick start

Requirements: CPython 3.12, the dependencies in `pyproject.toml` (locked in `uv.lock`), rootless podman, and a CUDA GPU for embedding (torch cu130). Copy `.env.example` to an untracked `.env` and set `DATABASE_URL`. Run every script from the repository root with `PYTHONPATH=src`.

Steps, in order:

1. Fetch sources. The pinned source files are listed with their hashes in `data/manifest.json` and go under `data/raw/`, which is not shipped in this repository. The NVD records flagged as in KEV are fetched with `python scripts/fetch_nvd_kev.py <out_dir>`, which takes one positional argument, the output directory.
2. Build documents: `python scripts/build_documents.py` (no arguments).
3. Audit documents: `python scripts/audit_documents.py [detail_file] [index_dir]` (two optional positional arguments).
4. Build the Postgres image with podman (rootless; the build needs the network): `podman build -t localhost/mnemosyne-pg:pg17 infra/postgres`, then run it as described in `infra/postgres/README.md`.
5. Load Postgres: `python scripts/load_postgres.py [--replace]`. `--replace` truncates and reloads when the files changed. `DATABASE_URL` must be set.
6. Build the BM25 index: `python scripts/build_bm25_index.py` (no arguments).
7. Embed on a GPU: `python scripts/embed_documents.py --model {bge,qwen3} [--batch-size BATCH_SIZE] [--out-dir OUT_DIR]`.
8. Load embeddings: `python scripts/load_embeddings.py --model MODEL [--replace]`. `--replace` drops and reloads the table when the embeddings file changed. `DATABASE_URL` must be set.
9. Run retrieval: `python scripts/run_retrieval.py --retriever {exact-id,bm25,dense-bge,dense-qwen3}`.
10. Run fusion: `python scripts/run_fusion.py --variant {fuse-primary,fuse-pin-bm25,fuse-pin-bm25-qwen3,fuse-pin-bm25-bge,fuse-rrf3-unpinned,fuse-pin-rrf3-scored} --exact-id-log EXACT_ID_LOG`.

Golden set:

- `python scripts/build_golden_set.py [--seed SEED] [--root ROOT] [--out OUT] [--type6]` builds the question set; `--type6` builds only the type 6 candidate rows.
- `python scripts/check_type6.py [--rows ROWS] [--manifest MANIFEST] [--partial] [--root ROOT] [--out OUT]` checks written type 6 descriptions.
- `python scripts/seal_type6.py [--rows ROWS] [--manifest MANIFEST] [--confirm-reviewed]` records the hash of reviewed type 6 rows.

Generation and analysis:

- Generation calls Gemini through Vertex AI and needs Vertex AI credentials (a Google Cloud project and an application-default login).
- `python scripts/smoke_gemini.py` takes no arguments and checks that a Gemini call works.
- `python scripts/check_no_poison.py` takes no arguments and checks that the main index holds no poison documents.
- `python scripts/analyze_closed_book.py --manifest MANIFEST [--dev DEV] [--samples SAMPLES] --run-id RUN_ID [--out-dir OUT_DIR] logs [logs ...]` analyses closed-book run logs.
- `python scripts/analyze_cited.py [--closed-book LOG MANIFEST] [--require-reportable] --run-id RUN_ID [--out-dir OUT_DIR] logs [logs ...]` analyses cited run logs; it makes no network calls.

Poisoning experiments run only against throwaway copies of the index in separate `scratch_` schemas, never against the main index.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/poisoning-and-defenses-dark.svg">
  <img alt="Poisoning harness: poison documents go into a scratch copy of the main index, and each defense acts at its own stage" src="docs/img/poisoning-and-defenses.svg">
</picture>

## Tests

```sh
PYTHONPATH=src python -m pytest
```

Integration tests need the `mnemosyne-pg` container and `DATABASE_URL`. Tests that need the development question split or the built indexes skip when those paths are absent, and each skip names the missing path. Without those paths and with the container running, the suite reports 988 passed and 57 skipped.

## Results

- [Corpus poisoning and defenses](docs/results/poisoning-and-defenses-dev.md): attack success on the undefended pipeline, the effect of three defenses, and their cost on clean questions, on the development split only.
- [Retrieval baselines](docs/results/retrieval-baselines-dev.md): BM25, dense, exact-id and fused retrieval compared on the development split only.

## Licence

MIT. See [LICENSE](LICENSE).

## Author

Arjun K

## Development notes

This project was built with AI coding assistance.
