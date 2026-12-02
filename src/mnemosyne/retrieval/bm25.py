"""BM25 retrieval through the pg_textsearch index on <schema>.documents(text).

pg_textsearch 1.0.0 scores are negative: the lower the score, the better the match, and a document with no query
term scores 0. The index scan returns matching documents only, while a sequential plan also returns the zero-score
rest, so zero-score rows are dropped and the result does not depend on the plan. The query string reaches
to_bm25query verbatim; the index's text_config does the tokenising and stemming.
"""

from collections.abc import Callable

import psycopg
from psycopg import sql

INDEX = "documents_bm25"
FETCH, KEEP = 200, 100
TIE_RULE = ("best score first as ordered by pg_textsearch (lowest, most negative, first); equal scores by doc_id"
            " ascending; zero-score rows (no query term) dropped; top 200 fetched, 100 kept")
CREATE_INDEX = "CREATE INDEX IF NOT EXISTS {i} ON {s}.documents USING bm25 (text) WITH (text_config = 'english')"


def order(scored: list[tuple[str, float]]) -> list[tuple[str, float]]:
    """(doc_id, score) rows by TIE_RULE without the cut; raises on a positive score or a repeated doc_id."""
    if any(score > 0 for _, score in scored):
        raise ValueError("positive pg_textsearch score: lower-is-better no longer holds")
    if len({doc_id for doc_id, _ in scored}) != len(scored):
        raise ValueError("duplicate doc_id in the fetched rows")
    return sorted(((d, s) for d, s in scored if s != 0), key=lambda row: (row[1], row[0]))


def retrieve(query: str, search: Callable[[str], list[tuple[str, float]]]) -> list[str]:
    """The top KEEP doc_ids for query; search maps a query to its fetched (doc_id, score) rows."""
    return [doc_id for doc_id, _ in order(search(query))[:KEEP]]


def boundary_tie(ranked: list[tuple[str, float]], keep: int = KEEP) -> bool:
    """True when the scores at ranks keep and keep + 1 of an ordered list are equal."""
    return len(ranked) > keep and ranked[keep - 1][1] == ranked[keep][1]


def search_sql(schema: str = "mnemosyne", fetch: int = FETCH) -> sql.Composed:
    """The production query; the index name is schema-qualified because to_bm25query resolves it by name."""
    return sql.SQL("SELECT doc_id, text <@> to_bm25query(%(q)s, %(i)s) FROM {s}.documents"
                   " ORDER BY text <@> to_bm25query(%(q)s, %(i)s) LIMIT {n}").format(
        s=sql.Identifier(schema), n=sql.Literal(fetch))


def pg_search(conn: psycopg.Connection, schema: str = "mnemosyne", fetch: int = FETCH
              ) -> Callable[[str], list[tuple[str, float]]]:
    """A search over the BM25 index of <schema>.documents returning up to fetch (doc_id, score) rows."""
    stmt, index = search_sql(schema, fetch), f"{schema}.{INDEX}"
    return lambda query: [(d, s) for d, s in conn.execute(stmt, {"q": query, "i": index})]


def ensure_index(conn: psycopg.Connection, schema: str = "mnemosyne") -> bool:
    """Create the extension and the BM25 index if missing; True when this call created the index."""
    exists = conn.execute("SELECT 1 FROM pg_indexes WHERE schemaname = %s AND indexname = %s",
                          [schema, INDEX]).fetchone() is not None
    conn.execute("CREATE EXTENSION IF NOT EXISTS pg_textsearch")
    conn.execute(sql.SQL(CREATE_INDEX).format(i=sql.Identifier(INDEX), s=sql.Identifier(schema)))
    return not exists


def extension_versions(conn: psycopg.Connection) -> dict[str, str]:
    return dict(conn.execute("SELECT extname, extversion FROM pg_extension ORDER BY extname").fetchall())
