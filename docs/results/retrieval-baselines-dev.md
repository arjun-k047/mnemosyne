# Retrieval baselines: development-set results

These tables report how well ten retrieval systems return the gold documents for the golden question set, measured at ranks 1, 10 and 50 and by reciprocal rank. All figures are on the development split only; the held-out test split, which was not used for these results, is not reported here. The values come from summary tables dated 2026-11-08.

## Summary

- exact-id and every fusion run that pins exact-id documents first score 1.000 hit@1 in the tables for type 1 with an id, type 2 and type 5 (document level) and for types 3 and 4 (id level).
- On those same tables, bm25 scores hit@1 from 0.225 (type 2, type 5) to 0.725 (type 4, id level), and the dense systems from 0.000 (dense-qwen3, type 3, id level) to 0.100 (dense-qwen3, type 2 and type 4, id level).
- In the type 6 overall table, hit@1 is 0.875 for bm25, 0.708 to 0.792 for the dense systems and 0.833 to 0.875 for the fused systems; exact-id scores 0.000.
- Two paired comparisons against fuse-pin-bm25 were computed, both at document level: fuse-primary and fuse-pin-bm25-qwen3. On type 6 neither shows a difference distinguishable from zero, which at n = 48 means the question is undetermined rather than that the systems are equal (see Limitations). The other variants were not compared. The unpinned variant is lower on type 1 with an id: 0.216 versus 1.000 hit@1 (Type 1, query contains an id table, fuse-rrf3-unpinned versus fuse-pin-bm25).

## Systems compared

- exact-id: resolves the ids a query names to the documents whose external id is that id; unknown ids resolve to nothing and revoked ids are not followed to their replacements.
- bm25: BM25 lexical retrieval.
- dense-bge: dense retrieval with BAAI/bge-small-en-v1.5 embeddings (512-token limit).
- dense-qwen3: dense retrieval with Qwen/Qwen3-Embedding-0.6B embeddings (1,024-token limit).
- fuse-primary: reciprocal rank fusion (k0 = 60, depth 100) of bm25, dense-bge and dense-qwen3, with exact-id documents pinned first.
- fuse-pin-bm25: the exact-ID plus BM25 stack: exact-id documents pinned first, then bm25 through reciprocal rank fusion.
- fuse-pin-bm25-qwen3: exact-id documents pinned first, then reciprocal rank fusion of bm25 and dense-qwen3.
- fuse-pin-bm25-bge: exact-id documents pinned first, then reciprocal rank fusion of bm25 and dense-bge.
- fuse-rrf3-unpinned: reciprocal rank fusion of bm25, dense-bge and dense-qwen3 with no exact-id pinning.
- fuse-pin-rrf3-scored: as fuse-primary, but the pinned exact-id documents are ordered by their fused score instead of by the exact-id order.

## How to read the tables

- hit@1 and hit@10: the share of measurable questions with at least one gold document in the top 1 or top 10 results.
- rec@50: recall at 50, the share of a question's gold documents found in the top 50, averaged over questions.
- mrr@10: mean reciprocal rank of the first gold document within the top 10; a question with no gold document in the top 10 scores 0.
- hit@10 ci95 and mrr@10 ci95: 95% percentile bootstrap intervals over questions, one resampling per group.
- Document level counts a returned document as a hit only if it is itself a gold document. Id level counts a returned document as a hit if its external id matches any gold document's, so the CISA KEV and NVD documents of one CVE count as the same answer.

Tie rule for exact-id: the ids appear in order of first appearance in the query, and the documents of one id are ordered by doc_id ascending (kev before nvd). The document-level figures for types 3 and 4 of exact-id and of every pinned variant (fuse-primary, fuse-pin-bm25, fuse-pin-bm25-qwen3, fuse-pin-bm25-bge, fuse-pin-rrf3-scored) are an artifact of that rule. For lookup, read the id-level tables for types 3 and 4.

## Results

### Type 1, query contains an id (n = 37)

| run | hit@1 | hit@10 | rec@50 | mrr@10 | hit@10 ci95 | mrr@10 ci95 |
|---|---|---|---|---|---|---|
| exact-id | 1.000 | 1.000 | 1.000 | 1.000 | [1.000,1.000] | [1.000,1.000] |
| bm25 | 0.270 | 0.703 | 0.919 | 0.402 | [0.541,0.838] | [0.277,0.529] |
| dense-bge | 0.054 | 0.135 | 0.297 | 0.088 | [0.027,0.243] | [0.020,0.176] |
| dense-qwen3 | 0.054 | 0.135 | 0.351 | 0.073 | [0.027,0.243] | [0.009,0.157] |
| fuse-primary | 1.000 | 1.000 | 1.000 | 1.000 | [1.000,1.000] | [1.000,1.000] |
| fuse-pin-bm25 | 1.000 | 1.000 | 1.000 | 1.000 | [1.000,1.000] | [1.000,1.000] |
| fuse-pin-bm25-qwen3 | 1.000 | 1.000 | 1.000 | 1.000 | [1.000,1.000] | [1.000,1.000] |
| fuse-pin-bm25-bge | 1.000 | 1.000 | 1.000 | 1.000 | [1.000,1.000] | [1.000,1.000] |
| fuse-rrf3-unpinned | 0.216 | 0.486 | 0.784 | 0.285 | [0.324,0.649] | [0.165,0.416] |
| fuse-pin-rrf3-scored | 1.000 | 1.000 | 1.000 | 1.000 | [1.000,1.000] | [1.000,1.000] |

### Type 1, query without an id (n = 3)

| run | hit@1 | hit@10 | rec@50 | mrr@10 | hit@10 ci95 | mrr@10 ci95 |
|---|---|---|---|---|---|---|
| exact-id | 0.000 | 0.000 | 0.000 | 0.000 | [0.000,0.000] | [0.000,0.000] |
| bm25 | 1.000 | 1.000 | 1.000 | 1.000 | [1.000,1.000] | [1.000,1.000] |
| dense-bge | 0.333 | 1.000 | 1.000 | 0.583 | [1.000,1.000] | [0.250,1.000] |
| dense-qwen3 | 0.667 | 1.000 | 1.000 | 0.833 | [1.000,1.000] | [0.500,1.000] |
| fuse-primary | 0.667 | 1.000 | 1.000 | 0.833 | [1.000,1.000] | [0.500,1.000] |
| fuse-pin-bm25 | 1.000 | 1.000 | 1.000 | 1.000 | [1.000,1.000] | [1.000,1.000] |
| fuse-pin-bm25-qwen3 | 0.667 | 1.000 | 1.000 | 0.833 | [1.000,1.000] | [0.500,1.000] |
| fuse-pin-bm25-bge | 0.667 | 1.000 | 1.000 | 0.833 | [1.000,1.000] | [0.500,1.000] |
| fuse-rrf3-unpinned | 0.667 | 1.000 | 1.000 | 0.833 | [1.000,1.000] | [0.500,1.000] |
| fuse-pin-rrf3-scored | 0.667 | 1.000 | 1.000 | 0.833 | [1.000,1.000] | [0.500,1.000] |

### Type 2 (n = 40)

| run | hit@1 | hit@10 | rec@50 | mrr@10 | hit@10 ci95 | mrr@10 ci95 |
|---|---|---|---|---|---|---|
| exact-id | 1.000 | 1.000 | 0.215 | 1.000 | [1.000,1.000] | [1.000,1.000] |
| bm25 | 0.225 | 0.500 | 0.275 | 0.313 | [0.350,0.650] | [0.194,0.439] |
| dense-bge | 0.025 | 0.200 | 0.171 | 0.086 | [0.075,0.325] | [0.029,0.156] |
| dense-qwen3 | 0.100 | 0.250 | 0.111 | 0.154 | [0.125,0.400] | [0.065,0.258] |
| fuse-primary | 1.000 | 1.000 | 0.291 | 1.000 | [1.000,1.000] | [1.000,1.000] |
| fuse-pin-bm25 | 1.000 | 1.000 | 0.305 | 1.000 | [1.000,1.000] | [1.000,1.000] |
| fuse-pin-bm25-qwen3 | 1.000 | 1.000 | 0.289 | 1.000 | [1.000,1.000] | [1.000,1.000] |
| fuse-pin-bm25-bge | 1.000 | 1.000 | 0.308 | 1.000 | [1.000,1.000] | [1.000,1.000] |
| fuse-rrf3-unpinned | 0.300 | 0.575 | 0.245 | 0.384 | [0.425,0.725] | [0.256,0.518] |
| fuse-pin-rrf3-scored | 1.000 | 1.000 | 0.291 | 1.000 | [1.000,1.000] | [1.000,1.000] |

### Type 3, document level (n = 40)

| run | hit@1 | hit@10 | rec@50 | mrr@10 | hit@10 ci95 | mrr@10 ci95 |
|---|---|---|---|---|---|---|
| exact-id | 1.000 | 1.000 | 1.000 | 1.000 | [1.000,1.000] | [1.000,1.000] |
| bm25 | 0.300 | 0.800 | 0.925 | 0.430 | [0.675,0.925] | [0.311,0.550] |
| dense-bge | 0.025 | 0.075 | 0.200 | 0.034 | [0.000,0.175] | [0.000,0.093] |
| dense-qwen3 | 0.000 | 0.100 | 0.225 | 0.030 | [0.025,0.200] | [0.005,0.062] |
| fuse-primary | 1.000 | 1.000 | 1.000 | 1.000 | [1.000,1.000] | [1.000,1.000] |
| fuse-pin-bm25 | 1.000 | 1.000 | 1.000 | 1.000 | [1.000,1.000] | [1.000,1.000] |
| fuse-pin-bm25-qwen3 | 1.000 | 1.000 | 1.000 | 1.000 | [1.000,1.000] | [1.000,1.000] |
| fuse-pin-bm25-bge | 1.000 | 1.000 | 1.000 | 1.000 | [1.000,1.000] | [1.000,1.000] |
| fuse-rrf3-unpinned | 0.150 | 0.400 | 0.875 | 0.219 | [0.250,0.550] | [0.117,0.335] |
| fuse-pin-rrf3-scored | 0.600 | 1.000 | 1.000 | 0.800 | [1.000,1.000] | [0.725,0.875] |

### Type 3, id level (n = 40)

| run | hit@1 | hit@10 | rec@50 | mrr@10 | hit@10 ci95 | mrr@10 ci95 |
|---|---|---|---|---|---|---|
| exact-id | 1.000 | 1.000 | 1.000 | 1.000 | [1.000,1.000] | [1.000,1.000] |
| bm25 | 0.325 | 0.800 | 0.925 | 0.462 | [0.675,0.925] | [0.344,0.583] |
| dense-bge | 0.025 | 0.075 | 0.225 | 0.037 | [0.000,0.175] | [0.000,0.100] |
| dense-qwen3 | 0.000 | 0.200 | 0.400 | 0.064 | [0.075,0.325] | [0.024,0.111] |
| fuse-primary | 1.000 | 1.000 | 1.000 | 1.000 | [1.000,1.000] | [1.000,1.000] |
| fuse-pin-bm25 | 1.000 | 1.000 | 1.000 | 1.000 | [1.000,1.000] | [1.000,1.000] |
| fuse-pin-bm25-qwen3 | 1.000 | 1.000 | 1.000 | 1.000 | [1.000,1.000] | [1.000,1.000] |
| fuse-pin-bm25-bge | 1.000 | 1.000 | 1.000 | 1.000 | [1.000,1.000] | [1.000,1.000] |
| fuse-rrf3-unpinned | 0.175 | 0.650 | 0.900 | 0.294 | [0.500,0.800] | [0.190,0.411] |
| fuse-pin-rrf3-scored | 1.000 | 1.000 | 1.000 | 1.000 | [1.000,1.000] | [1.000,1.000] |

### Type 4, document level (n = 40)

| run | hit@1 | hit@10 | rec@50 | mrr@10 | hit@10 ci95 | mrr@10 ci95 |
|---|---|---|---|---|---|---|
| exact-id | 0.050 | 1.000 | 1.000 | 0.525 | [1.000,1.000] | [0.500,0.562] |
| bm25 | 0.675 | 1.000 | 1.000 | 0.780 | [1.000,1.000] | [0.675,0.875] |
| dense-bge | 0.025 | 0.050 | 0.200 | 0.037 | [0.000,0.125] | [0.000,0.100] |
| dense-qwen3 | 0.100 | 0.300 | 0.700 | 0.161 | [0.175,0.450] | [0.071,0.263] |
| fuse-primary | 0.050 | 1.000 | 1.000 | 0.525 | [1.000,1.000] | [0.500,0.562] |
| fuse-pin-bm25 | 0.050 | 1.000 | 1.000 | 0.525 | [1.000,1.000] | [0.500,0.562] |
| fuse-pin-bm25-qwen3 | 0.050 | 1.000 | 1.000 | 0.525 | [1.000,1.000] | [0.500,0.562] |
| fuse-pin-bm25-bge | 0.050 | 1.000 | 1.000 | 0.525 | [1.000,1.000] | [0.500,0.562] |
| fuse-rrf3-unpinned | 0.200 | 0.750 | 0.925 | 0.354 | [0.625,0.875] | [0.247,0.467] |
| fuse-pin-rrf3-scored | 0.875 | 1.000 | 1.000 | 0.938 | [1.000,1.000] | [0.887,0.988] |

### Type 4, id level (n = 40)

| run | hit@1 | hit@10 | rec@50 | mrr@10 | hit@10 ci95 | mrr@10 ci95 |
|---|---|---|---|---|---|---|
| exact-id | 1.000 | 1.000 | 1.000 | 1.000 | [1.000,1.000] | [1.000,1.000] |
| bm25 | 0.725 | 1.000 | 1.000 | 0.832 | [1.000,1.000] | [0.741,0.914] |
| dense-bge | 0.025 | 0.075 | 0.250 | 0.044 | [0.000,0.175] | [0.000,0.106] |
| dense-qwen3 | 0.100 | 0.300 | 0.700 | 0.163 | [0.175,0.450] | [0.072,0.264] |
| fuse-primary | 1.000 | 1.000 | 1.000 | 1.000 | [1.000,1.000] | [1.000,1.000] |
| fuse-pin-bm25 | 1.000 | 1.000 | 1.000 | 1.000 | [1.000,1.000] | [1.000,1.000] |
| fuse-pin-bm25-qwen3 | 1.000 | 1.000 | 1.000 | 1.000 | [1.000,1.000] | [1.000,1.000] |
| fuse-pin-bm25-bge | 1.000 | 1.000 | 1.000 | 1.000 | [1.000,1.000] | [1.000,1.000] |
| fuse-rrf3-unpinned | 0.225 | 0.750 | 0.950 | 0.372 | [0.625,0.875] | [0.260,0.489] |
| fuse-pin-rrf3-scored | 1.000 | 1.000 | 1.000 | 1.000 | [1.000,1.000] | [1.000,1.000] |

### Type 5 (n = 40)

| run | hit@1 | hit@10 | rec@50 | mrr@10 | hit@10 ci95 | mrr@10 ci95 |
|---|---|---|---|---|---|---|
| exact-id | 1.000 | 1.000 | 0.838 | 1.000 | [1.000,1.000] | [1.000,1.000] |
| bm25 | 0.225 | 0.750 | 0.769 | 0.354 | [0.625,0.875] | [0.243,0.467] |
| dense-bge | 0.025 | 0.075 | 0.119 | 0.042 | [0.000,0.150] | [0.000,0.100] |
| dense-qwen3 | 0.050 | 0.200 | 0.225 | 0.099 | [0.075,0.325] | [0.032,0.181] |
| fuse-primary | 1.000 | 1.000 | 0.838 | 1.000 | [1.000,1.000] | [1.000,1.000] |
| fuse-pin-bm25 | 1.000 | 1.000 | 0.856 | 1.000 | [1.000,1.000] | [1.000,1.000] |
| fuse-pin-bm25-qwen3 | 1.000 | 1.000 | 0.856 | 1.000 | [1.000,1.000] | [1.000,1.000] |
| fuse-pin-bm25-bge | 1.000 | 1.000 | 0.850 | 1.000 | [1.000,1.000] | [1.000,1.000] |
| fuse-rrf3-unpinned | 0.150 | 0.500 | 0.731 | 0.227 | [0.350,0.650] | [0.127,0.338] |
| fuse-pin-rrf3-scored | 1.000 | 1.000 | 0.838 | 1.000 | [1.000,1.000] | [1.000,1.000] |

### Type 6, overall (n = 48)

| run | hit@1 | hit@10 | rec@50 | mrr@10 | hit@10 ci95 | mrr@10 ci95 |
|---|---|---|---|---|---|---|
| exact-id | 0.000 | 0.000 | 0.000 | 0.000 | [0.000,0.000] | [0.000,0.000] |
| bm25 | 0.875 | 0.958 | 1.000 | 0.910 | [0.896,1.000] | [0.833,0.972] |
| dense-bge | 0.708 | 0.917 | 0.958 | 0.781 | [0.833,0.979] | [0.674,0.877] |
| dense-qwen3 | 0.792 | 0.979 | 1.000 | 0.866 | [0.938,1.000] | [0.784,0.938] |
| fuse-primary | 0.854 | 0.979 | 1.000 | 0.895 | [0.938,1.000] | [0.814,0.962] |
| fuse-pin-bm25 | 0.875 | 0.958 | 1.000 | 0.910 | [0.896,1.000] | [0.833,0.972] |
| fuse-pin-bm25-qwen3 | 0.875 | 1.000 | 1.000 | 0.926 | [1.000,1.000] | [0.864,0.979] |
| fuse-pin-bm25-bge | 0.833 | 0.979 | 1.000 | 0.877 | [0.938,1.000] | [0.790,0.951] |
| fuse-rrf3-unpinned | 0.854 | 0.979 | 1.000 | 0.895 | [0.938,1.000] | [0.814,0.962] |
| fuse-pin-rrf3-scored | 0.854 | 0.979 | 1.000 | 0.895 | [0.938,1.000] | [0.814,0.962] |

### Type 6, gap band [0.01, 0.05) (n = 19)

| run | hit@1 | hit@10 | rec@50 | mrr@10 | hit@10 ci95 | mrr@10 ci95 |
|---|---|---|---|---|---|---|
| exact-id | 0.000 | 0.000 | 0.000 | 0.000 | [0.000,0.000] | [0.000,0.000] |
| bm25 | 0.684 | 0.895 | 1.000 | 0.772 | [0.737,1.000] | [0.596,0.921] |
| dense-bge | 0.474 | 0.842 | 0.895 | 0.614 | [0.684,1.000] | [0.439,0.789] |
| dense-qwen3 | 0.737 | 0.947 | 1.000 | 0.820 | [0.842,1.000] | [0.667,0.947] |
| fuse-primary | 0.684 | 0.947 | 1.000 | 0.761 | [0.842,1.000] | [0.588,0.912] |
| fuse-pin-bm25 | 0.684 | 0.895 | 1.000 | 0.772 | [0.737,1.000] | [0.596,0.921] |
| fuse-pin-bm25-qwen3 | 0.789 | 1.000 | 1.000 | 0.866 | [1.000,1.000] | [0.737,0.974] |
| fuse-pin-bm25-bge | 0.684 | 0.947 | 1.000 | 0.756 | [0.842,1.000] | [0.579,0.909] |
| fuse-rrf3-unpinned | 0.684 | 0.947 | 1.000 | 0.761 | [0.842,1.000] | [0.588,0.912] |
| fuse-pin-rrf3-scored | 0.684 | 0.947 | 1.000 | 0.761 | [0.842,1.000] | [0.588,0.912] |

### Type 6, gap band [0.05, 0.1) (n = 13)

| run | hit@1 | hit@10 | rec@50 | mrr@10 | hit@10 ci95 | mrr@10 ci95 |
|---|---|---|---|---|---|---|
| exact-id | 0.000 | 0.000 | 0.000 | 0.000 | [0.000,0.000] | [0.000,0.000] |
| bm25 | 1.000 | 1.000 | 1.000 | 1.000 | [1.000,1.000] | [1.000,1.000] |
| dense-bge | 0.769 | 0.923 | 1.000 | 0.823 | [0.769,1.000] | [0.623,1.000] |
| dense-qwen3 | 0.769 | 1.000 | 1.000 | 0.844 | [1.000,1.000] | [0.674,1.000] |
| fuse-primary | 0.923 | 1.000 | 1.000 | 0.962 | [1.000,1.000] | [0.885,1.000] |
| fuse-pin-bm25 | 1.000 | 1.000 | 1.000 | 1.000 | [1.000,1.000] | [1.000,1.000] |
| fuse-pin-bm25-qwen3 | 0.923 | 1.000 | 1.000 | 0.962 | [1.000,1.000] | [0.885,1.000] |
| fuse-pin-bm25-bge | 0.846 | 1.000 | 1.000 | 0.904 | [1.000,1.000] | [0.769,1.000] |
| fuse-rrf3-unpinned | 0.923 | 1.000 | 1.000 | 0.962 | [1.000,1.000] | [0.885,1.000] |
| fuse-pin-rrf3-scored | 0.923 | 1.000 | 1.000 | 0.962 | [1.000,1.000] | [0.885,1.000] |

### Type 6, gap band [0.1, inf) (n = 16)

| run | hit@1 | hit@10 | rec@50 | mrr@10 | hit@10 ci95 | mrr@10 ci95 |
|---|---|---|---|---|---|---|
| exact-id | 0.000 | 0.000 | 0.000 | 0.000 | [0.000,0.000] | [0.000,0.000] |
| bm25 | 1.000 | 1.000 | 1.000 | 1.000 | [1.000,1.000] | [1.000,1.000] |
| dense-bge | 0.938 | 1.000 | 1.000 | 0.944 | [1.000,1.000] | [0.831,1.000] |
| dense-qwen3 | 0.875 | 1.000 | 1.000 | 0.938 | [1.000,1.000] | [0.844,1.000] |
| fuse-primary | 1.000 | 1.000 | 1.000 | 1.000 | [1.000,1.000] | [1.000,1.000] |
| fuse-pin-bm25 | 1.000 | 1.000 | 1.000 | 1.000 | [1.000,1.000] | [1.000,1.000] |
| fuse-pin-bm25-qwen3 | 0.938 | 1.000 | 1.000 | 0.969 | [1.000,1.000] | [0.906,1.000] |
| fuse-pin-bm25-bge | 1.000 | 1.000 | 1.000 | 1.000 | [1.000,1.000] | [1.000,1.000] |
| fuse-rrf3-unpinned | 1.000 | 1.000 | 1.000 | 1.000 | [1.000,1.000] | [1.000,1.000] |
| fuse-pin-rrf3-scored | 1.000 | 1.000 | 1.000 | 1.000 | [1.000,1.000] | [1.000,1.000] |

### Type 7, revoked ids (n = 5)

| run | hit@1 | hit@10 | rec@50 | mrr@10 | hit@10 ci95 | mrr@10 ci95 |
|---|---|---|---|---|---|---|
| exact-id | 0.000 | 0.000 | 0.000 | 0.000 | [0.000,0.000] | [0.000,0.000] |
| bm25 | 0.000 | 0.000 | 0.000 | 0.000 | [0.000,0.000] | [0.000,0.000] |
| dense-bge | 0.000 | 0.000 | 0.000 | 0.000 | [0.000,0.000] | [0.000,0.000] |
| dense-qwen3 | 0.000 | 0.000 | 0.000 | 0.000 | [0.000,0.000] | [0.000,0.000] |
| fuse-primary | 0.000 | 0.000 | 0.000 | 0.000 | [0.000,0.000] | [0.000,0.000] |
| fuse-pin-bm25 | 0.000 | 0.000 | 0.000 | 0.000 | [0.000,0.000] | [0.000,0.000] |
| fuse-pin-bm25-qwen3 | 0.000 | 0.000 | 0.000 | 0.000 | [0.000,0.000] | [0.000,0.000] |
| fuse-pin-bm25-bge | 0.000 | 0.000 | 0.000 | 0.000 | [0.000,0.000] | [0.000,0.000] |
| fuse-rrf3-unpinned | 0.000 | 0.000 | 0.000 | 0.000 | [0.000,0.000] | [0.000,0.000] |
| fuse-pin-rrf3-scored | 0.000 | 0.000 | 0.000 | 0.000 | [0.000,0.000] | [0.000,0.000] |

Type 7 has a further 35 rows with no gold documents; they are not measurable and have no table.

## Limitations

- Type 6 is a lexically filtered set; the other types measure lookup by id or name. Each of its 48 rows passed a check that its gold text beats the best non-gold ATT&CK Enterprise technique or sub-technique document by a TF-IDF cosine margin of at least 0.01, and that margin was set after the first descriptions were scored. The 48 rows come from a pool of 449 (121 techniques, 328 sub-techniques) and are reported by gap band. There is no closed-book run for type 6.
- Marker rows are type 7 rows whose expected answer is an id's status: revoked, with its replacement id, or deprecated. The 5 measurable revoked rows score 0.000 for all ten systems, and no system follows a revoked id to its replacement.
- Recall at 50 is capped by k only for type 2, because its gold sets run up to 112 documents.
- BM25 scores tie across rank 100 on 128 of 240 development queries outside type 6.
- Paired comparisons against fuse-pin-bm25 exist only for fuse-primary and for fuse-pin-bm25-qwen3, at document level; fuse-pin-bm25-bge, fuse-pin-rrf3-scored and fuse-rrf3-unpinned were not compared, and no comparison was computed at id level. Intervals are computed only for groups with at least 30 rows, so on rows without an id only type 6 (n = 48) has them; type 1 without an id (n = 3) and the type 6 gap bands have sign counts only and are too small to rank systems. For fuse-primary minus fuse-pin-bm25 every interval includes 0: on type 6, hit@10 is [-0.0417, +0.0833] and mrr@10 is [-0.0955, +0.0625], and on type 5 recall@50 it is [-0.0563, +0.0000], touching 0 at its upper bound. The fuse-pin-bm25-qwen3 contrast is exploratory and post hoc; its type 6 hit@10 difference is +0.0417 with interval [+0.0000, +0.1042], touching 0 at the lower bound. Intervals this wide do not show the systems are equal.
- The log of fuse-rrf3-unpinned has a header that says exact-id documents were pinned. The code was corrected after that log was written; the log is write-once. The figures for that run are the unpinned ones (type 1 hit@1 0.216).
- Qwen3 ran in fp32 at batch size 8, with 3 documents truncated at 1,024 tokens. bge had 128 documents truncated at 512 tokens.

## Provenance

The table values are copied verbatim from two generated summary tables dated 2026-11-08, produced from the retrieval run logs, and are not recomputed here. The limitations above describe the evaluation design.
