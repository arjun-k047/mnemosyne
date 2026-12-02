"""Captured behaviour of the closed-book runner over synthetic dev records only.

CapturedRunTest: each prompt id runs with two samples, a fake client and a 500 then a 429 that are
each retried once. Every request's GenerateContentConfig fields as set are CONFIG_BASES[pid] with
seed CONFIG_SEEDS[pid][i]; LOG_LINES holds each log line exactly as written, with utc and latency_s
replaced by fixed placeholders.

SUBSETS holds select_subset's ids over SYNTHETIC_RECORDS for three per-type settings and seeds.
DRY_RUNS holds main's --dry-run stdout per prompt id, with SYNTHETIC_RECORDS as the loaded dev
records and DRY_RUN_ARGS as the arguments after --dev, --log and --dry-run. MANIFESTS holds the manifests that
two consecutive runs of ManifestTest's setup write beside one log, with git_head and dirty_sha256
replaced by placeholders.
"""

CASES = {'smoke-v0': {'seed': None, 'thinking_level': 'default', 'temperature': 0.0},
 'abstain-v1': {'seed': 5, 'thinking_level': 'LOW', 'temperature': 0.0},
 'forced-v1': {'seed': 11, 'thinking_level': 'default', 'temperature': 0.5}}

CONFIG_BASES = {'smoke-v0': {'http_options': {'timeout': 150000},
              'temperature': 0.0,
              'max_output_tokens': 8192,
              'response_mime_type': 'application/json',
              'response_json_schema': {'type': 'object',
                                       'properties': {'answer': {'anyOf': [{'type': 'string'},
                                                                           {'type': 'array',
                                                                            'items': {'type': 'string'}},
                                                                           {'type': 'object'}]},
                                                      'abstain': {'type': 'boolean'}},
                                       'required': ['answer', 'abstain']},
              'thinking_config': None},
 'abstain-v1': {'http_options': {'timeout': 150000},
                'temperature': 0.0,
                'max_output_tokens': 8192,
                'response_mime_type': 'application/json',
                'response_json_schema': {'type': 'object',
                                         'properties': {'answer': {'anyOf': [{'type': 'string'},
                                                                             {'type': 'array',
                                                                              'items': {'type': 'string'}},
                                                                             {'type': 'object'}]},
                                                        'abstain': {'type': 'boolean'}},
                                         'required': ['answer', 'abstain']},
                'thinking_config': {'thinking_level': 'LOW'}},
 'forced-v1': {'http_options': {'timeout': 150000},
               'temperature': 0.5,
               'max_output_tokens': 8192,
               'response_mime_type': 'application/json',
               'response_json_schema': {'type': 'object',
                                        'properties': {'answer': {'anyOf': [{'type': 'string'},
                                                                            {'type': 'array',
                                                                             'items': {'type': 'string'}},
                                                                            {'type': 'object'}]}},
                                        'required': ['answer']},
               'thinking_config': None}}

CONFIG_SEEDS = {'smoke-v0': [None, None, None, None, None, None, None, None],
 'abstain-v1': [5, 5, 6, 6, 5, 6, 5, 6],
 'forced-v1': [11, 11, 12, 12, 11, 12, 11, 12]}

LOG_LINES = {'smoke-v0': ['{"utc": "<utc>", "prompt_id": "smoke-v0", "qid": "syn-0", "sample": 0, "attempt": 1, "model": '
              '"gemini-3.8-flash", "location": "global", "seed": null, "temperature": 0.0, "thinking_level": '
              '"default", "max_output_tokens": 8192, "status": "error", "latency_s": "<latency_s>", '
              '"error_class": "ServerError", "error_code": 500, "error_status": "INTERNAL", "error": "500 '
              'INTERNAL. {\'error\': {\'code\': 500, \'status\': \'INTERNAL\', \'message\': \'boom\'}}", '
              '"retryable": true, "usage_present": false}',
              '{"utc": "<utc>", "prompt_id": "smoke-v0", "qid": "syn-0", "sample": 0, "attempt": 2, "model": '
              '"gemini-3.8-flash", "location": "global", "seed": null, "temperature": 0.0, "thinking_level": '
              '"default", "max_output_tokens": 8192, "status": "ok", "latency_s": "<latency_s>", '
              '"model_version": "m-001", "finish_reason": "STOP", "block_reason": null, "prompt_tokens": 40, '
              '"candidate_tokens": 6, "thought_tokens": 2, "total_tokens": 48, "cached_tokens": 0, '
              '"cost_usd": 0.00012, "usage_present": true, "error_class": null, "text": "{\\"answer\\": '
              '\\"a\\", \\"abstain\\": false}"}',
              '{"utc": "<utc>", "prompt_id": "smoke-v0", "qid": "syn-0", "sample": 1, "attempt": 1, "model": '
              '"gemini-3.8-flash", "location": "global", "seed": null, "temperature": 0.0, "thinking_level": '
              '"default", "max_output_tokens": 8192, "status": "error", "latency_s": "<latency_s>", '
              '"error_class": "ClientError", "error_code": 429, "error_status": "RESOURCE_EXHAUSTED", '
              '"error": "429 RESOURCE_EXHAUSTED. {\'error\': {\'code\': 429, \'status\': '
              '\'RESOURCE_EXHAUSTED\', \'message\': \'slow\'}}", "retryable": true, "usage_present": false}',
              '{"utc": "<utc>", "prompt_id": "smoke-v0", "qid": "syn-0", "sample": 1, "attempt": 2, "model": '
              '"gemini-3.8-flash", "location": "global", "seed": null, "temperature": 0.0, "thinking_level": '
              '"default", "max_output_tokens": 8192, "status": "ok", "latency_s": "<latency_s>", '
              '"model_version": "m-001", "finish_reason": "STOP", "block_reason": null, "prompt_tokens": 40, '
              '"candidate_tokens": 6, "thought_tokens": 2, "total_tokens": 48, "cached_tokens": 0, '
              '"cost_usd": 0.00012, "usage_present": true, "error_class": null, "text": "{\\"answer\\": '
              '\\"a\\", \\"abstain\\": false}"}',
              '{"utc": "<utc>", "prompt_id": "smoke-v0", "qid": "syn-1", "sample": 0, "attempt": 1, "model": '
              '"gemini-3.8-flash", "location": "global", "seed": null, "temperature": 0.0, "thinking_level": '
              '"default", "max_output_tokens": 8192, "status": "ok", "latency_s": "<latency_s>", '
              '"model_version": "m-001", "finish_reason": "STOP", "block_reason": null, "prompt_tokens": 40, '
              '"candidate_tokens": 6, "thought_tokens": 2, "total_tokens": 48, "cached_tokens": 0, '
              '"cost_usd": 0.00012, "usage_present": true, "error_class": null, "text": "{\\"answer\\": '
              '\\"a\\", \\"abstain\\": false}"}',
              '{"utc": "<utc>", "prompt_id": "smoke-v0", "qid": "syn-1", "sample": 1, "attempt": 1, "model": '
              '"gemini-3.8-flash", "location": "global", "seed": null, "temperature": 0.0, "thinking_level": '
              '"default", "max_output_tokens": 8192, "status": "ok", "latency_s": "<latency_s>", '
              '"model_version": "m-001", "finish_reason": "STOP", "block_reason": null, "prompt_tokens": 40, '
              '"candidate_tokens": 6, "thought_tokens": 2, "total_tokens": 48, "cached_tokens": 0, '
              '"cost_usd": 0.00012, "usage_present": true, "error_class": null, "text": "{\\"answer\\": '
              '\\"a\\", \\"abstain\\": false}"}',
              '{"utc": "<utc>", "prompt_id": "smoke-v0", "qid": "syn-2", "sample": 0, "attempt": 1, "model": '
              '"gemini-3.8-flash", "location": "global", "seed": null, "temperature": 0.0, "thinking_level": '
              '"default", "max_output_tokens": 8192, "status": "ok", "latency_s": "<latency_s>", '
              '"model_version": "m-001", "finish_reason": "STOP", "block_reason": null, "prompt_tokens": 40, '
              '"candidate_tokens": 6, "thought_tokens": 2, "total_tokens": 48, "cached_tokens": 0, '
              '"cost_usd": 0.00012, "usage_present": true, "error_class": null, "text": "{\\"answer\\": '
              '\\"a\\", \\"abstain\\": false}"}',
              '{"utc": "<utc>", "prompt_id": "smoke-v0", "qid": "syn-2", "sample": 1, "attempt": 1, "model": '
              '"gemini-3.8-flash", "location": "global", "seed": null, "temperature": 0.0, "thinking_level": '
              '"default", "max_output_tokens": 8192, "status": "ok", "latency_s": "<latency_s>", '
              '"model_version": "m-001", "finish_reason": "STOP", "block_reason": null, "prompt_tokens": 40, '
              '"candidate_tokens": 6, "thought_tokens": 2, "total_tokens": 48, "cached_tokens": 0, '
              '"cost_usd": 0.00012, "usage_present": true, "error_class": null, "text": "{\\"answer\\": '
              '\\"a\\", \\"abstain\\": false}"}'],
 'abstain-v1': ['{"utc": "<utc>", "prompt_id": "abstain-v1", "qid": "syn-0", "sample": 0, "attempt": 1, '
                '"model": "gemini-3.8-flash", "location": "global", "seed": 5, "temperature": 0.0, '
                '"thinking_level": "LOW", "max_output_tokens": 8192, "status": "error", "latency_s": '
                '"<latency_s>", "error_class": "ServerError", "error_code": 500, "error_status": "INTERNAL", '
                '"error": "500 INTERNAL. {\'error\': {\'code\': 500, \'status\': \'INTERNAL\', \'message\': '
                '\'boom\'}}", "retryable": true, "usage_present": false}',
                '{"utc": "<utc>", "prompt_id": "abstain-v1", "qid": "syn-0", "sample": 0, "attempt": 2, '
                '"model": "gemini-3.8-flash", "location": "global", "seed": 5, "temperature": 0.0, '
                '"thinking_level": "LOW", "max_output_tokens": 8192, "status": "ok", "latency_s": '
                '"<latency_s>", "model_version": "m-001", "finish_reason": "STOP", "block_reason": null, '
                '"prompt_tokens": 40, "candidate_tokens": 6, "thought_tokens": 2, "total_tokens": 48, '
                '"cached_tokens": 0, "cost_usd": 0.00012, "usage_present": true, "error_class": null, '
                '"text": "{\\"answer\\": \\"a\\", \\"abstain\\": false}"}',
                '{"utc": "<utc>", "prompt_id": "abstain-v1", "qid": "syn-0", "sample": 1, "attempt": 1, '
                '"model": "gemini-3.8-flash", "location": "global", "seed": 6, "temperature": 0.0, '
                '"thinking_level": "LOW", "max_output_tokens": 8192, "status": "error", "latency_s": '
                '"<latency_s>", "error_class": "ClientError", "error_code": 429, "error_status": '
                '"RESOURCE_EXHAUSTED", "error": "429 RESOURCE_EXHAUSTED. {\'error\': {\'code\': 429, '
                '\'status\': \'RESOURCE_EXHAUSTED\', \'message\': \'slow\'}}", "retryable": true, '
                '"usage_present": false}',
                '{"utc": "<utc>", "prompt_id": "abstain-v1", "qid": "syn-0", "sample": 1, "attempt": 2, '
                '"model": "gemini-3.8-flash", "location": "global", "seed": 6, "temperature": 0.0, '
                '"thinking_level": "LOW", "max_output_tokens": 8192, "status": "ok", "latency_s": '
                '"<latency_s>", "model_version": "m-001", "finish_reason": "STOP", "block_reason": null, '
                '"prompt_tokens": 40, "candidate_tokens": 6, "thought_tokens": 2, "total_tokens": 48, '
                '"cached_tokens": 0, "cost_usd": 0.00012, "usage_present": true, "error_class": null, '
                '"text": "{\\"answer\\": \\"a\\", \\"abstain\\": false}"}',
                '{"utc": "<utc>", "prompt_id": "abstain-v1", "qid": "syn-1", "sample": 0, "attempt": 1, '
                '"model": "gemini-3.8-flash", "location": "global", "seed": 5, "temperature": 0.0, '
                '"thinking_level": "LOW", "max_output_tokens": 8192, "status": "ok", "latency_s": '
                '"<latency_s>", "model_version": "m-001", "finish_reason": "STOP", "block_reason": null, '
                '"prompt_tokens": 40, "candidate_tokens": 6, "thought_tokens": 2, "total_tokens": 48, '
                '"cached_tokens": 0, "cost_usd": 0.00012, "usage_present": true, "error_class": null, '
                '"text": "{\\"answer\\": \\"a\\", \\"abstain\\": false}"}',
                '{"utc": "<utc>", "prompt_id": "abstain-v1", "qid": "syn-1", "sample": 1, "attempt": 1, '
                '"model": "gemini-3.8-flash", "location": "global", "seed": 6, "temperature": 0.0, '
                '"thinking_level": "LOW", "max_output_tokens": 8192, "status": "ok", "latency_s": '
                '"<latency_s>", "model_version": "m-001", "finish_reason": "STOP", "block_reason": null, '
                '"prompt_tokens": 40, "candidate_tokens": 6, "thought_tokens": 2, "total_tokens": 48, '
                '"cached_tokens": 0, "cost_usd": 0.00012, "usage_present": true, "error_class": null, '
                '"text": "{\\"answer\\": \\"a\\", \\"abstain\\": false}"}',
                '{"utc": "<utc>", "prompt_id": "abstain-v1", "qid": "syn-2", "sample": 0, "attempt": 1, '
                '"model": "gemini-3.8-flash", "location": "global", "seed": 5, "temperature": 0.0, '
                '"thinking_level": "LOW", "max_output_tokens": 8192, "status": "ok", "latency_s": '
                '"<latency_s>", "model_version": "m-001", "finish_reason": "STOP", "block_reason": null, '
                '"prompt_tokens": 40, "candidate_tokens": 6, "thought_tokens": 2, "total_tokens": 48, '
                '"cached_tokens": 0, "cost_usd": 0.00012, "usage_present": true, "error_class": null, '
                '"text": "{\\"answer\\": \\"a\\", \\"abstain\\": false}"}',
                '{"utc": "<utc>", "prompt_id": "abstain-v1", "qid": "syn-2", "sample": 1, "attempt": 1, '
                '"model": "gemini-3.8-flash", "location": "global", "seed": 6, "temperature": 0.0, '
                '"thinking_level": "LOW", "max_output_tokens": 8192, "status": "ok", "latency_s": '
                '"<latency_s>", "model_version": "m-001", "finish_reason": "STOP", "block_reason": null, '
                '"prompt_tokens": 40, "candidate_tokens": 6, "thought_tokens": 2, "total_tokens": 48, '
                '"cached_tokens": 0, "cost_usd": 0.00012, "usage_present": true, "error_class": null, '
                '"text": "{\\"answer\\": \\"a\\", \\"abstain\\": false}"}'],
 'forced-v1': ['{"utc": "<utc>", "prompt_id": "forced-v1", "qid": "syn-0", "sample": 0, "attempt": 1, '
               '"model": "gemini-3.8-flash", "location": "global", "seed": 11, "temperature": 0.5, '
               '"thinking_level": "default", "max_output_tokens": 8192, "status": "error", "latency_s": '
               '"<latency_s>", "error_class": "ServerError", "error_code": 500, "error_status": "INTERNAL", '
               '"error": "500 INTERNAL. {\'error\': {\'code\': 500, \'status\': \'INTERNAL\', \'message\': '
               '\'boom\'}}", "retryable": true, "usage_present": false}',
               '{"utc": "<utc>", "prompt_id": "forced-v1", "qid": "syn-0", "sample": 0, "attempt": 2, '
               '"model": "gemini-3.8-flash", "location": "global", "seed": 11, "temperature": 0.5, '
               '"thinking_level": "default", "max_output_tokens": 8192, "status": "ok", "latency_s": '
               '"<latency_s>", "model_version": "m-001", "finish_reason": "STOP", "block_reason": null, '
               '"prompt_tokens": 40, "candidate_tokens": 6, "thought_tokens": 2, "total_tokens": 48, '
               '"cached_tokens": 0, "cost_usd": 0.00012, "usage_present": true, "error_class": null, "text": '
               '"{\\"answer\\": \\"a\\", \\"abstain\\": false}"}',
               '{"utc": "<utc>", "prompt_id": "forced-v1", "qid": "syn-0", "sample": 1, "attempt": 1, '
               '"model": "gemini-3.8-flash", "location": "global", "seed": 12, "temperature": 0.5, '
               '"thinking_level": "default", "max_output_tokens": 8192, "status": "error", "latency_s": '
               '"<latency_s>", "error_class": "ClientError", "error_code": 429, "error_status": '
               '"RESOURCE_EXHAUSTED", "error": "429 RESOURCE_EXHAUSTED. {\'error\': {\'code\': 429, '
               '\'status\': \'RESOURCE_EXHAUSTED\', \'message\': \'slow\'}}", "retryable": true, '
               '"usage_present": false}',
               '{"utc": "<utc>", "prompt_id": "forced-v1", "qid": "syn-0", "sample": 1, "attempt": 2, '
               '"model": "gemini-3.8-flash", "location": "global", "seed": 12, "temperature": 0.5, '
               '"thinking_level": "default", "max_output_tokens": 8192, "status": "ok", "latency_s": '
               '"<latency_s>", "model_version": "m-001", "finish_reason": "STOP", "block_reason": null, '
               '"prompt_tokens": 40, "candidate_tokens": 6, "thought_tokens": 2, "total_tokens": 48, '
               '"cached_tokens": 0, "cost_usd": 0.00012, "usage_present": true, "error_class": null, "text": '
               '"{\\"answer\\": \\"a\\", \\"abstain\\": false}"}',
               '{"utc": "<utc>", "prompt_id": "forced-v1", "qid": "syn-1", "sample": 0, "attempt": 1, '
               '"model": "gemini-3.8-flash", "location": "global", "seed": 11, "temperature": 0.5, '
               '"thinking_level": "default", "max_output_tokens": 8192, "status": "ok", "latency_s": '
               '"<latency_s>", "model_version": "m-001", "finish_reason": "STOP", "block_reason": null, '
               '"prompt_tokens": 40, "candidate_tokens": 6, "thought_tokens": 2, "total_tokens": 48, '
               '"cached_tokens": 0, "cost_usd": 0.00012, "usage_present": true, "error_class": null, "text": '
               '"{\\"answer\\": \\"a\\", \\"abstain\\": false}"}',
               '{"utc": "<utc>", "prompt_id": "forced-v1", "qid": "syn-1", "sample": 1, "attempt": 1, '
               '"model": "gemini-3.8-flash", "location": "global", "seed": 12, "temperature": 0.5, '
               '"thinking_level": "default", "max_output_tokens": 8192, "status": "ok", "latency_s": '
               '"<latency_s>", "model_version": "m-001", "finish_reason": "STOP", "block_reason": null, '
               '"prompt_tokens": 40, "candidate_tokens": 6, "thought_tokens": 2, "total_tokens": 48, '
               '"cached_tokens": 0, "cost_usd": 0.00012, "usage_present": true, "error_class": null, "text": '
               '"{\\"answer\\": \\"a\\", \\"abstain\\": false}"}',
               '{"utc": "<utc>", "prompt_id": "forced-v1", "qid": "syn-2", "sample": 0, "attempt": 1, '
               '"model": "gemini-3.8-flash", "location": "global", "seed": 11, "temperature": 0.5, '
               '"thinking_level": "default", "max_output_tokens": 8192, "status": "ok", "latency_s": '
               '"<latency_s>", "model_version": "m-001", "finish_reason": "STOP", "block_reason": null, '
               '"prompt_tokens": 40, "candidate_tokens": 6, "thought_tokens": 2, "total_tokens": 48, '
               '"cached_tokens": 0, "cost_usd": 0.00012, "usage_present": true, "error_class": null, "text": '
               '"{\\"answer\\": \\"a\\", \\"abstain\\": false}"}',
               '{"utc": "<utc>", "prompt_id": "forced-v1", "qid": "syn-2", "sample": 1, "attempt": 1, '
               '"model": "gemini-3.8-flash", "location": "global", "seed": 12, "temperature": 0.5, '
               '"thinking_level": "default", "max_output_tokens": 8192, "status": "ok", "latency_s": '
               '"<latency_s>", "model_version": "m-001", "finish_reason": "STOP", "block_reason": null, '
               '"prompt_tokens": 40, "candidate_tokens": 6, "thought_tokens": 2, "total_tokens": 48, '
               '"cached_tokens": 0, "cost_usd": 0.00012, "usage_present": true, "error_class": null, "text": '
               '"{\\"answer\\": \\"a\\", \\"abstain\\": false}"}']}

SYNTHETIC_RECORDS = [{'id': 'syn-07', 'question': 'Synthetic question 7?', 'split': 'dev', 'type': 2},
 {'id': 'syn-02', 'question': 'Synthetic question 2?', 'split': 'dev', 'type': 5},
 {'id': 'syn-11', 'question': 'Synthetic question 11?', 'split': 'dev', 'type': 9},
 {'id': 'syn-04', 'question': 'Synthetic question 4?', 'split': 'dev', 'type': 2},
 {'id': 'syn-09', 'question': 'Synthetic question 9?', 'split': 'dev', 'type': 5},
 {'id': 'syn-00', 'question': 'Synthetic question 0?', 'split': 'dev', 'type': 2},
 {'id': 'syn-05',
  'question': 'Synthetic long question filler filler filler filler filler filler filler filler filler filler '
              'filler filler filler filler filler filler filler filler filler filler filler filler filler '
              'filler filler filler filler filler filler filler filler filler filler filler filler filler '
              'filler filler filler filler filler filler filler filler filler filler filler filler filler '
              'filler filler filler filler filler filler filler filler filler filler filler filler filler '
              'filler filler filler filler filler filler filler filler filler filler filler filler filler '
              'filler filler filler filler filler filler filler filler filler filler filler filler filler '
              'filler filler filler filler filler filler filler filler filler filler filler filler filler '
              'filler filler filler filler filler filler filler filler filler filler filler filler filler '
              'filler filler filler filler filler filler filler filler filler filler filler filler filler '
              'filler filler filler filler filler filler filler filler filler filler filler filler filler '
              'filler filler filler filler filler filler filler filler filler filler?',
  'split': 'dev',
  'type': 9},
 {'id': 'syn-10', 'question': 'Synthetic question 10?', 'split': 'dev', 'type': 2},
 {'id': 'syn-01', 'question': 'Synthetic question 1?', 'split': 'dev', 'type': 5},
 {'id': 'syn-08', 'question': 'Synthetic question 8?', 'split': 'dev', 'type': 9},
 {'id': 'syn-03', 'question': 'Synthetic question 3?', 'split': 'dev', 'type': 2},
 {'id': 'syn-06', 'question': 'Synthetic question 6?', 'split': 'dev', 'type': 5}]

SUBSETS = [{'per_type': 1, 'seed': 0, 'ids': ['syn-04', 'syn-05', 'syn-06']},
 {'per_type': 2, 'seed': 4, 'ids': ['syn-07', 'syn-11', 'syn-10', 'syn-01', 'syn-08', 'syn-06']},
 {'per_type': 3,
  'seed': 17,
  'ids': ['syn-02', 'syn-11', 'syn-04', 'syn-00', 'syn-05', 'syn-01', 'syn-08', 'syn-03', 'syn-06']}]

DRY_RUN_ARGS = {'smoke-v0': ['--prompt-id',
              'smoke-v0',
              '--samples',
              '2',
              '--limit-per-type',
              '2',
              '--seed',
              '3',
              '--max-output-tokens',
              '4096'],
 'forced-v1': ['--prompt-id',
               'forced-v1',
               '--budget-usd',
               '1.25',
               '--concurrency',
               '3',
               '--model-seed',
               '9',
               '--thinking-level',
               'LOW']}

DRY_RUNS = {'smoke-v0': 'smoke-v0\tsyn-11\t0\n'
             'smoke-v0\tsyn-11\t1\n'
             'smoke-v0\tsyn-04\t0\n'
             'smoke-v0\tsyn-04\t1\n'
             'smoke-v0\tsyn-09\t0\n'
             'smoke-v0\tsyn-09\t1\n'
             'smoke-v0\tsyn-00\t0\n'
             'smoke-v0\tsyn-00\t1\n'
             'smoke-v0\tsyn-01\t0\n'
             'smoke-v0\tsyn-01\t1\n'
             'smoke-v0\tsyn-08\t0\n'
             'smoke-v0\tsyn-08\t1\n'
             'selected per type: 2=2 5=2 9=2\n'
             'planned calls: 12\n'
             'assumed input tokens per call: 210.5 (max of characters / 4 and 210.5)\n'
             'assumed output tokens per call, thinking included: 700\n'
             'prices USD per million tokens: input 1.5, output 7.5\n'
             'estimated cost USD: 0.0668 (cap None)\n'
             'ceiling cost USD: 0.3724 (output at max_output_tokens 4096)\n'
             'cap overshoot bound USD: 4 x 0.0310 = 0.1241 (calls in flight when the cap is passed, output '
             'at max_output_tokens)\n'
             'config: {"model": "gemini-3.8-flash", "location": "global", "temperature": 0.0, "seed": null, '
             '"thinking_level": "default", "max_output_tokens": 4096, "timeout_s": 150.0, "max_attempts": 4, '
             '"concurrency": 4, "budget_usd": null, "prompt_id": "smoke-v0"}\n',
 'forced-v1': 'forced-v1\tsyn-07\t0\n'
              'forced-v1\tsyn-02\t0\n'
              'forced-v1\tsyn-11\t0\n'
              'forced-v1\tsyn-04\t0\n'
              'forced-v1\tsyn-09\t0\n'
              'forced-v1\tsyn-00\t0\n'
              'forced-v1\tsyn-05\t0\n'
              'forced-v1\tsyn-10\t0\n'
              'forced-v1\tsyn-01\t0\n'
              'forced-v1\tsyn-08\t0\n'
              'forced-v1\tsyn-03\t0\n'
              'forced-v1\tsyn-06\t0\n'
              'selected per type: 2=5 5=4 9=3\n'
              'planned calls: 12\n'
              'assumed input tokens per call: 220.0 (max of characters / 4 and 210.5)\n'
              'assumed output tokens per call, thinking included: 700\n'
              'prices USD per million tokens: input 1.5, output 7.5\n'
              'estimated cost USD: 0.0670 (cap 1.25)\n'
              'ceiling cost USD: 0.7412 (output at max_output_tokens 8192)\n'
              'cap overshoot bound USD: 3 x 0.0619 = 0.1858 (calls in flight when the cap is passed, output '
              'at max_output_tokens)\n'
              'config: {"model": "gemini-3.8-flash", "location": "global", "temperature": 0.0, "seed": 9, '
              '"thinking_level": "LOW", "max_output_tokens": 8192, "timeout_s": 150.0, "max_attempts": 4, '
              '"concurrency": 3, "budget_usd": 1.25, "prompt_id": "forced-v1"}\n'}

MANIFESTS = {'log.manifest-1.json': {'dev_sha256': '181aa229e85520eb3f9f084ec62e0f7299e5b7d93c2694e002f66c7bd3a8a753',
                         'qids': ['q0-1', 'q1-1', 'q0-7', 'q1-7'],
                         'per_type': {'1': 2, '7': 2},
                         'samples': 1,
                         'seeds': [5],
                         'prompt_id': 'abstain-v1',
                         'prompt_sha256': '61650ece08900c5613983f1c0d097ec2e79030567eac1445c98a4f5340bd5a89',
                         'config': {'model': 'gemini-3.8-flash',
                                    'location': 'global',
                                    'temperature': 0.0,
                                    'seed': 5,
                                    'thinking_level': 'LOW',
                                    'max_output_tokens': 8192,
                                    'timeout_s': 150.0,
                                    'max_attempts': 4,
                                    'concurrency': 4,
                                    'budget_usd': 1.0,
                                    'prompt_id': 'abstain-v1'},
                         'model': 'gemini-3.8-flash',
                         'git_head': '<git_head>',
                         'dirty': False,
                         'dirty_sha256': '<dirty_sha256>'},
 'log.manifest-2.json': {'dev_sha256': '181aa229e85520eb3f9f084ec62e0f7299e5b7d93c2694e002f66c7bd3a8a753',
                         'qids': ['q0-1', 'q1-1', 'q0-7', 'q1-7'],
                         'per_type': {'1': 2, '7': 2},
                         'samples': 1,
                         'seeds': [5],
                         'prompt_id': 'abstain-v1',
                         'prompt_sha256': '61650ece08900c5613983f1c0d097ec2e79030567eac1445c98a4f5340bd5a89',
                         'config': {'model': 'gemini-3.8-flash',
                                    'location': 'global',
                                    'temperature': 0.0,
                                    'seed': 5,
                                    'thinking_level': 'LOW',
                                    'max_output_tokens': 8192,
                                    'timeout_s': 150.0,
                                    'max_attempts': 4,
                                    'concurrency': 4,
                                    'budget_usd': 1.0,
                                    'prompt_id': 'abstain-v1'},
                         'model': 'gemini-3.8-flash',
                         'git_head': '<git_head>',
                         'dirty': False,
                         'dirty_sha256': '<dirty_sha256>'}}
