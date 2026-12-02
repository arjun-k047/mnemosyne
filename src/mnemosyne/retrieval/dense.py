"""Exact cosine retrieval over a pgvector embeddings table.

Queries get the model's query prompt through embed.embed_queries; documents were embedded without one. The
tables carry no ANN index, so ORDER BY the cosine distance scans every row. The table name comes only from
pg_embeddings.TABLES, keyed by model slug.
"""

import gc
import sys
from pathlib import Path
from typing import Any

import psycopg
from huggingface_hub import try_to_load_from_cache
from pgvector.psycopg import register_vector
from psycopg import sql

from mnemosyne.ingest import embed
from mnemosyne.ingest.pg_embeddings import TABLES

DEPTH = 100
OPERATOR = "<=>"
SCAN = "exact scan, no ANN index"
ORDER = "ORDER BY distance, doc_id"
SEARCH = "SELECT doc_id, embedding <=> %s AS distance FROM {s}.{t} ORDER BY distance, doc_id LIMIT %s"


class DenseRetriever:
    """A retriever for the run harness: called with a query, returns up to depth doc_ids, nearest first."""

    def __init__(self, slug: str, connection: psycopg.Connection, model: Any = None, depth: int = DEPTH,
                 schema: str = "mnemosyne") -> None:
        if slug not in TABLES:
            raise ValueError(f"unknown model slug {slug!r}; expected one of {sorted(TABLES)}")
        self.spec, self.conn, self.model, self.depth, self.schema = embed.SPECS[slug], connection, model, depth, schema
        self.stmt = sql.SQL(SEARCH).format(s=sql.Identifier(schema), t=sql.Identifier(TABLES[slug][0]))
        self.tie_rule = (f"cosine distance ({OPERATOR}) ascending, equal distances by doc_id ascending ({ORDER});"
                         f" {SCAN}; top {depth}")
        register_vector(connection)

    def _model(self) -> Any:
        if self.model is None:
            self.model = embed.load_model(self.spec)
        return self.model

    def scored(self, query: str) -> list[tuple[str, float]]:
        """(doc_id, cosine similarity) pairs, nearest first; similarity is 1 minus the pgvector distance."""
        q = embed.embed_queries(self._model(), [query], batch_size=1)[0]
        return [(doc_id, 1 - distance) for doc_id, distance in self.conn.execute(self.stmt, [q, self.depth])]

    def __call__(self, query: str) -> list[str]:
        return [doc_id for doc_id, _ in self.scored(query)]

    def close(self) -> None:
        self.model = None
        gc.collect()
        # torch is only in sys.modules when a real model was loaded; a fake model leaves nothing on the GPU.
        if "torch" in sys.modules:
            sys.modules["torch"].cuda.empty_cache()

    def header_extra(self) -> dict[str, Any]:
        """What the run's numbers depend on beyond the harness header; raises when no load of the model is
        recorded or the model is not in the local cache."""
        s = sql.Identifier(self.schema)
        row = self.conn.execute(sql.SQL("SELECT npy_sha256 FROM {s}.embedding_loads WHERE model = %s"
                                        " ORDER BY embedding_load_id DESC LIMIT 1").format(s=s),
                                [self.spec.slug]).fetchone()
        if row is None:
            raise LookupError(f"no embedding_loads row for {self.spec.slug} in {self.schema}")
        config = try_to_load_from_cache(self.spec.model_id, "config.json")
        if not isinstance(config, str):
            raise FileNotFoundError(f"config.json for {self.spec.model_id} is not in the cache")
        (version,) = self.conn.execute("SELECT extversion FROM pg_extension WHERE extname = 'vector'").fetchone()
        # The snapshot directory name in the local cache is the resolved commit sha, as in embed_documents.py.
        return {"model_id": self.spec.model_id, "revision": Path(config).parent.name, "dtype": self.spec.dtype,
                "query_prompt": self._model().prompts["query"], "npy_sha256": row[0][:8], "vector_version": version,
                "operator": OPERATOR, "scan": SCAN, "depth": self.depth, "tie_rule": ORDER}
