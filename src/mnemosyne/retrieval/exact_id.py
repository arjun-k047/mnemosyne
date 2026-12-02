"""Exact-id retrieval: the ids a query names resolve to the documents whose external id is that id.

Unknown ids resolve to nothing, and revoked ids are not followed to their replacements.
"""

from collections.abc import Callable

import psycopg
from psycopg import sql

from mnemosyne.ingest.extract import candidate_ids

TIE_RULE = ("ids in order of first appearance in the query; documents of one id ordered by doc_id ascending"
            " (kev before nvd)")


def retrieve(query: str, lookup: Callable[[str], list[str]]) -> list[str]:
    """doc_ids of the ids in query, ranked by TIE_RULE without repeats; lookup maps an ext_id to its doc_ids."""
    ranked = {}
    for ext_id in candidate_ids(query):
        for doc_id in sorted(lookup(ext_id)):
            ranked[doc_id] = None
    return list(ranked)


def pg_lookup(conn: psycopg.Connection, schema: str = "mnemosyne") -> Callable[[str], list[str]]:
    """A lookup over <schema>.documents that returns the doc_ids of one ext_id in doc_id order."""
    stmt = sql.SQL("SELECT doc_id FROM {}.documents WHERE ext_id = %s ORDER BY doc_id").format(sql.Identifier(schema))
    return lambda ext_id: [doc_id for (doc_id,) in conn.execute(stmt, [ext_id])]
