# Mnemosyne: a Security Knowledge RAG with a Poisoning Harness

A retrieval-augmented question-answering system over public security knowledge (MITRE ATT&CK, CISA KEV, and a bounded slice of NVD), intended to be evaluated both on retrieval quality and on robustness to corpus poisoning. Document building, the golden question set and a closed-book baseline are built. Postgres loading, embeddings, and BM25, dense, exact-ID and fused retrieval are built. Per-run logs are not included in this repository. Generation with citations, the poisoning harness and the defenses are not built yet.

Status: retrieval baselines built and evaluated on the development set (results in [docs/results/retrieval-baselines-dev.md](docs/results/retrieval-baselines-dev.md)); generation with citations not started.

The test split of the golden question set, `data/golden/test.jsonl`, is held out and kept out of version control. Tests and audit checks that need it are skipped when it is absent.

## Development notes

This project was built with AI coding assistance.
