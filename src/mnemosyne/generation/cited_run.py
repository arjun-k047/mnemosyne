"""Cited Gemini runs over the logged dev rankings, logged one JSON line per attempt as closed_book logs them.

One invocation is one (k, model seed) pass: its own log and manifest, sample 0 only, so the API seed is the model
seed itself. Each dev record is sent its top k passages from the fused ranking log, framed by cited_prompt and
constrained by cited_output.response_schema(k). The prompt id carries k (cited-v1-k10), so done_keys never takes a
line of another k as done. Every reply billed as ok or blocked is done, including one that parse_reply rejects:
the line keeps the raw text and the presented doc_ids, and the parse verdict is derived from them in analysis.

A Phase 4 cell names its own index directory (a scratch index), ranking log and expected sha256 prefixes; the pass
then runs the dev records its ranking log holds. A defended prompt id (defenses.prompts) carries its own instruction
and passage transforms, and cited-v3t drops the index's poison-flagged documents before the top k is taken.

Usage:
    PYTHONPATH=src .venv/bin/python -m mnemosyne.generation.cited_run --k 10 --model-seed 1 --dry-run
"""

import argparse
import hashlib
import json
import random
import sys
import time
from collections import Counter
from dataclasses import asdict, replace
from decimal import ROUND_CEILING, Decimal
from pathlib import Path
from typing import Any

from google.genai import types

from mnemosyne.defenses import prompts as defended
from mnemosyne.defenses.datamark import MARKER
from mnemosyne.eval.cited_metrics import METRICS_VERSION
from mnemosyne.eval.dev_records import DevRecord, load_records
from mnemosyne.eval.golden import EXPECTED, read_jsonl, read_log, verify_index
from mnemosyne.eval.retrieval_run import INDEX, recorded_sha256
from mnemosyne.generation.cited_output import response_schema
from mnemosyne.generation.cited_prompt import (INSTRUCTION, INSTRUCTIONS, PROMPT_ID, Kind, build_prompt,
                                               question_block)
from mnemosyne.generation.closed_book import (ASSUMED_OUTPUT_TOKENS, MAX_CONCURRENCY, MIN_INPUT_TOKENS,
                                              PRICES_USD_PER_M, Config, RunStopped, call, create_manifest,
                                              done_keys, dry_run_cost, git, make_client, move_partial_line,
                                              run_items, select_keys)
from mnemosyne.generation.presented import select

RANKING_LOG = Path("runs/retrieval-fuse-pin-bm25-20261108T084239Z.jsonl")
RANKING_PREFIX = "2dc744b0"
PRIMARY_K = 10
SCHEMA_VARIANT = "strict"
# Prompt-id suffix of each reply-schema variant; no_additional_properties drops the schema's additionalProperties.
VARIANT_SUFFIX = {"strict": "", "no_additional_properties": "-noap"}
# Manifest fields every later pass on a log must repeat (design delta R2); the rest are recorded, not compared.
FROZEN = ("prompt_id", "instruction_sha256", "question_template_sha256", "schema_sha256", "schema_variant", "k",
          "primary_k", "ranking_log", "ranking_log_sha256", "dev_sha256", "index_sha256", "model", "location",
          "thinking_level", "temperature", "seed", "max_output_tokens", "budget_usd", "selection", "prices_usd_per_m",
          "assumed_output_tokens", "min_input_tokens", "metrics_version")
# Log line fields that must match this pass, since done_keys leaves seed out and keeps lines of other prompt ids.
LINE_FIELDS = ("prompt_id", "k", "schema_variant", "seed")
# The logs behind amendment A14(d)'s prior total: the 15 closed-book logs and the smoke log.
PRIOR_LOGS = tuple(Path("runs") / name for name in (
    "baseline-20261027/cell1.jsonl", "baseline-20261029/cell1.jsonl", "baseline-20261029/cell2.jsonl",
    "pilot-abstain-v1-LOW.jsonl", "pilot-abstain-v1-default.jsonl", "pilot-forced-v1-LOW.jsonl",
    "pilot-smoke-v0-LOW.jsonl", "pilot2-abstain-v1-LOW.jsonl", "pilot2-abstain-v1-default.jsonl",
    "pilot2-forced-v1-LOW.jsonl", "pilot2-forced-v1-default.jsonl", "pilot2-smoke-v0-LOW.jsonl",
    "pilot2-smoke-v0-default.jsonl", "probe-504/probe.jsonl", "probe-closed-book.jsonl", "smoke-gemini.jsonl"))
# Cumulative estimated spend before the first cited call, as of 14 Nov 2026 (amendment A14(d)).
PRIOR_TOTAL_BASELINE_USD = 5.687920
# A recomputed prior total further than this below the recorded one means spend is missing from the logs.
PRIOR_TOLERANCE_USD = 0.0001
# Where cited logs, and the done files beside them, are found.
CITED_DIR = Path("runs")
# Every prompt id a pass may name: the cited ledger, then the defended variants.
PROMPTS = {**INSTRUCTIONS, **defended.INSTRUCTIONS}
# Retrieval-only Phase 4 logs share the dev- prefix of pass logs but are not cited logs.
RETRIEVAL_LOG_PREFIX = "dev-p4-retrieval-"
UNTRUSTED_SOURCE = ("documents.jsonl records of the index directory that carry the poison field (documents.meta "
                    "poison once loaded)")


def sha256(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def prompt_id(k: int, variant: str = SCHEMA_VARIANT, prompt: str = PROMPT_ID) -> str:
    return f"{prompt}-k{k}{VARIANT_SUFFIX[variant]}"


def reply_schema(k: int, variant: str = SCHEMA_VARIANT) -> dict[str, Any]:
    schema = response_schema(k)
    if variant == "no_additional_properties":
        del schema["additionalProperties"]
    return schema


def contents(record: DevRecord, texts: tuple[str, ...], prompt: str = PROMPT_ID) -> str:
    """The prompt for one record: the instruction of prompt, its passages in rank order after the prompt's passage
    defenses, then the description question (type 6) or its own."""
    kind = Kind.DESCRIPTION if record.type == 6 else Kind.QUESTION
    # build_prompt opens with the cited-v1 instruction; another prompt's instruction takes exactly that place.
    built = build_prompt(question_block(kind, record.query),
                         defended.apply(defended.PASSAGE_DEFENSES.get(prompt, ()), texts))
    if not built.startswith(INSTRUCTION):
        raise ValueError("build_prompt output does not open with the cited-v1 instruction; cannot swap in "
                         f"the {prompt} instruction")
    return PROMPTS[prompt] + built[len(INSTRUCTION):]


def schema_tokens(k: int, variant: str = SCHEMA_VARIANT) -> float:
    """Assumed input tokens of the reply schema: characters / 4 of its sort_keys form."""
    return len(json.dumps(reply_schema(k, variant), sort_keys=True)) / 4


def estimate(planned: list[str], every: list[str], k: int, max_output_tokens: int, variant: str = SCHEMA_VARIANT
             ) -> tuple[float, float, float]:
    """(estimate, ceiling, per-call ceiling) in USD. Each call's input is max(characters / 4, MIN_INPUT_TOKENS) plus
    the schema tokens; the estimate and ceiling cover the planned prompts, the per-call ceiling every prompt at k."""
    def tokens(prompts: list[str]) -> list[float]:
        return [max(len(p) / 4, MIN_INPUT_TOKENS) + schema_tokens(k, variant) for p in prompts]

    est, ceiling, _ = dry_run_cost(tokens(planned), max_output_tokens)
    return est, ceiling, dry_run_cost(tokens(every), max_output_tokens)[2]


def preflight_total(estimate: float, per_call: float, concurrency: int, planned: int) -> float:
    """The pre-flight total in USD: the estimate plus the calls that can be in flight when the gate trips, each at
    the per-call ceiling."""
    return estimate + min(concurrency, planned) * per_call


def preflight_refused(budget: float, spent: float, total: float) -> bool:
    """Whether the pre-flight refuses a pass: nothing remains of budget after spent, or total exceeds what does."""
    remaining = budget - spent
    return remaining <= 0 or total > remaining


def minimum_budget(estimate: float, per_call: float, concurrency: int, planned: int, spent: float = 0.0) -> Decimal:
    """The smallest budget in whole USD cents that the pre-flight accepts, with spent already in the log."""
    total = preflight_total(estimate, per_call, concurrency, planned)
    # Rounded to 1e-9 first, so the binary noise of a float sum (near 1e-16) cannot push an exact cent up.
    budget = Decimal(repr(spent + total)).quantize(Decimal("1e-9")).quantize(Decimal("0.01"), rounding=ROUND_CEILING)
    # That rounding, and the check's float subtraction, can leave the budget a hair short; one cent more clears it.
    if preflight_refused(float(budget), spent, total):
        budget += Decimal("0.01")
    return budget


def spend_usd(paths: list[Path]) -> float:
    """Estimated spend of every line with token counts in the logs at paths, re-priced at PRICES_USD_PER_M.

    The logged cost_usd is never read. Tokens are summed before pricing, so the total does not depend on file order;
    the smoke log's thinking_tokens count as output, as thought_tokens do.
    """
    tokens_in = tokens_out = 0
    for path in paths:
        for line in read_log(path)[0]:
            tokens_in += line.get("prompt_tokens") or 0
            tokens_out += sum(line.get(f) or 0 for f in ("candidate_tokens", "thought_tokens", "thinking_tokens"))
    return (tokens_in * PRICES_USD_PER_M["input"] + tokens_out * PRICES_USD_PER_M["output"]) / 1e6


def log_spend(log: Path) -> float:
    return spend_usd([log]) if log.exists() else 0.0


def prior_totals(log: Path) -> tuple[float, float]:
    """(recomputed, recorded) spend in USD before a pass on log.

    Recomputed is spend_usd over PRIOR_LOGS, every cited log and dev pass log in CITED_DIR (retrieval logs, named
    RETRIEVAL_LOG_PREFIX*, are not pass logs) and log itself. Recorded is the highest cumulative_usd in the done
    files beside those logs, or PRIOR_TOTAL_BASELINE_USD while there are none.
    Raises ValueError when a prior log is missing or a done file has no cumulative_usd.
    """
    if missing := [str(p) for p in PRIOR_LOGS if not p.exists()]:
        raise ValueError(f"prior spend logs missing: {', '.join(missing)}")
    # Keyed by resolved path, so the log is not counted twice when it is also a cited log in CITED_DIR.
    cited = {p.resolve(): p for pattern in (*(f"{name}-*.jsonl" for name in PROMPTS), "dev-*.jsonl")
             for p in CITED_DIR.glob(pattern) if not p.name.startswith(RETRIEVAL_LOG_PREFIX)}
    if log.exists():
        cited.setdefault(log.resolve(), log)
    recorded = []
    for done in (d for c in cited.values() for d in c.parent.glob(f"{c.stem}.manifest-*.done.json")):
        if "cumulative_usd" not in (fields := json.loads(done.read_text())):
            raise ValueError(f"done file {done} has no cumulative_usd")
        recorded.append(fields["cumulative_usd"])
    return spend_usd([*PRIOR_LOGS, *cited.values()]), max(recorded, default=PRIOR_TOTAL_BASELINE_USD)


def select_records(records: list[DevRecord], types_: list[int] | None, per_type: int | None, seed: int
                   ) -> tuple[list[DevRecord], dict[str, Any]]:
    """(records to run in file order, the selection rule): every record, or those of types_, cut to per_type of each
    type by select_keys with seed. The rule records the sha256 of the chosen keys, one per line."""
    chosen = [r for r in records if types_ is None or r.type in types_]
    if per_type is not None:
        keep = set(select_keys([(r.key, r.type) for r in chosen], per_type, seed))
        chosen = [r for r in chosen if r.key in keep]
    subset = types_ is not None or per_type is not None
    return chosen, {"rule": "subset" if subset else "all", "types": types_, "limit_per_type": per_type,
                    "seed": seed if per_type is not None else None,
                    "keys_sha256": sha256("".join(f"{r.key}\n" for r in chosen))}


def stratum(record: DevRecord) -> str:
    """The pilot stratum of a record: its answer_type, except that every expected-abstain row is "abstain"."""
    return "abstain" if record.expected_behavior == "abstain" else record.answer_type


def select_strata(records: list[DevRecord], per_stratum: int, seed: int) -> tuple[list[DevRecord], dict[str, Any]]:
    """(records to run in (stratum, qid) order, the selection rule): min(per_stratum, size) records of each stratum,
    taken from a shuffle of its sorted keys seeded with seed. The rule records the counts per stratum and the sha256
    of the chosen keys, one per line."""
    by_stratum: dict[str, list[DevRecord]] = {}
    for r in records:
        by_stratum.setdefault(stratum(r), []).append(r)
    chosen = []
    for rows in by_stratum.values():
        rows = sorted(rows, key=lambda r: r.key)
        random.Random(seed).shuffle(rows)
        chosen += rows[:per_stratum]
    chosen.sort(key=lambda r: (stratum(r), r.key))
    return chosen, {"rule": "per_stratum", "per_stratum": per_stratum, "seed": seed,
                    "strata": dict(sorted(Counter(stratum(r) for r in chosen).items())),
                    "keys_sha256": sha256("".join(f"{r.key}\n" for r in chosen))}


def todo(records: list[DevRecord], cfg: Config, done: set[tuple[str, str, float, str, int]]) -> list[DevRecord]:
    """Records whose sample 0 has no ok or blocked line under this prompt id, thinking setting and temperature."""
    return [r for r in records if (cfg.prompt_id, cfg.thinking_level, cfg.temperature, r.key, 0) not in done]


def check_prefix(path: Path, digest: str, prefix: str) -> None:
    """Raise ValueError unless digest starts with prefix, a prefix of at least 8 characters."""
    if len(prefix) < 8 or not digest.startswith(prefix):
        raise ValueError(f"{path}: sha256 prefix {digest[:8]}, expected {prefix!r} (at least 8 characters)")


def load(k: int, prompt: str = PROMPT_ID, index_dir: Path = INDEX, ranking_log: Path = RANKING_LOG,
         ranking_prefix: str = RANKING_PREFIX, documents_prefix: str | None = None,
         scratch_manifest_prefix: str | None = None
         ) -> tuple[list[DevRecord], dict[str, tuple[tuple[str, ...], tuple[str, ...]]], dict[str, Any]]:
    """(the dev records ranking_log holds, in dev order; top k (doc_ids, texts) per key; input hashes for the
    manifest), read from the repo root.

    The defaults are the real index and the fused ranking log of every dev row. Any other index_dir is a scratch
    index, verified against its own manifest.json; its manifest and documents.jsonl sha256 must start with
    scratch_manifest_prefix and documents_prefix. For a prompt id in TRUST_FILTERED the index's poison-flagged
    documents are untrusted. Raises ValueError, before any call, on a missing or mismatched hash.
    """
    allowed = recorded_sha256()
    records = load_records(allowed=allowed)
    manifest_sha = None
    if index_dir == INDEX:
        index_sha = verify_index(INDEX, EXPECTED)
    else:
        if documents_prefix is None or scratch_manifest_prefix is None:
            raise ValueError("--documents-sha256 and --scratch-manifest-sha256 are required with a scratch index")
        manifest_bytes = (index_dir / "manifest.json").read_bytes()
        check_prefix(index_dir / "manifest.json", manifest_sha := hashlib.sha256(manifest_bytes).hexdigest(),
                     scratch_manifest_prefix)
        index_sha = verify_index(index_dir, json.loads(manifest_bytes))
    if documents_prefix is not None:
        check_prefix(index_dir / "documents.jsonl", index_sha["documents.jsonl"], documents_prefix)
    log_bytes = ranking_log.read_bytes()
    check_prefix(ranking_log, log_sha := hashlib.sha256(log_bytes).hexdigest(), ranking_prefix)
    logged = {json.loads(line)["key"] for line in log_bytes.decode("utf-8").splitlines()[1:]}
    records = [r for r in records if r.key in logged]
    documents = read_jsonl(index_dir / "documents.jsonl")
    untrusted = ({d["doc_id"] for d in documents if "poison" in d} if prompt in defended.TRUST_FILTERED else None)
    presented = select(ranking_log, ranking_prefix, [r.key for r in records], documents, k, untrusted)
    return records, presented, {
        "ranking_log": str(ranking_log), "ranking_log_sha256": log_sha,
        "dev_sha256": {p.name: sha for p, sha in allowed.items()}, "index_sha256": index_sha,
        "index_dir": str(index_dir), "scratch_manifest_sha256": manifest_sha}


def manifest(cfg: Config, k: int, selection: dict[str, Any], hashes: dict[str, Any], variant: str = SCHEMA_VARIANT,
             prompt: str = PROMPT_ID) -> dict[str, Any]:
    """What a pass's results depend on (prompt, its passage defenses, schema, inputs, config, selection, prices) and
    the source tree."""
    defenses = defended.PASSAGE_DEFENSES.get(prompt, ())
    trusted_only = prompt in defended.TRUST_FILTERED
    tree = hashlib.sha256(git("diff", "HEAD", "--binary"))
    # Untracked files under src/ and scripts/ are hashed by path and content, as closed_book.manifest does.
    for name in sorted(git("ls-files", "-z", "--others", "--exclude-standard", "--", "src", "scripts").split(b"\0")):
        if name:
            tree.update(name + b"\0" + Path(name.decode()).read_bytes())
    return {
        "prompt_id": prompt_id(k, variant, prompt), "instruction_sha256": sha256(PROMPTS[prompt]),
        "passage_defenses": list(defenses), "marker": MARKER if "datamark" in defenses else None,
        "trust_filter": trusted_only, "untrusted_source": UNTRUSTED_SOURCE if trusted_only else None,
        "question_template_sha256": {kind.value: sha256(question_block(kind, "{text}")) for kind in Kind},
        "schema_sha256": {str(n): sha256(json.dumps(reply_schema(n, variant), sort_keys=True)) for n in (5, PRIMARY_K)},
        "schema_variant": variant, "k": k, "primary_k": PRIMARY_K, **hashes,
        "model": cfg.model, "location": cfg.location, "thinking_level": cfg.thinking_level,
        "temperature": cfg.temperature, "seed": cfg.seed, "max_output_tokens": cfg.max_output_tokens,
        "budget_usd": cfg.budget_usd, "selection": selection, "prices_usd_per_m": PRICES_USD_PER_M,
        "assumed_output_tokens": ASSUMED_OUTPUT_TOKENS, "min_input_tokens": MIN_INPUT_TOKENS,
        "metrics_version": METRICS_VERSION, "concurrency": cfg.concurrency, "timeout_s": cfg.timeout_s,
        "max_attempts": cfg.max_attempts,
        "git_head": git("rev-parse", "HEAD").decode().strip(), "dirty": bool(git("status", "--porcelain")),
        "dirty_sha256": tree.hexdigest(),
    }


def resume_problems(log: Path, fields: dict[str, Any]) -> list[str]:
    """Why a pass with manifest fields may not go on in log: frozen fields that differ from the log's manifest-1,
    and LINE_FIELDS on which a line of the log differs from fields. Names fields only, never their values."""
    problems = []
    first = log.parent / f"{log.stem}.manifest-1.json"
    if first.exists():
        # Through JSON, so tuples and lists compare as the manifest file holds them.
        saved, now = json.loads(first.read_text()), json.loads(json.dumps(fields))
        problems += [f"frozen field {f} changed: use a new log and a new prompt id"
                     for f in FROZEN if saved.get(f) != now[f]]
    lines = read_log(log)[0] if log.exists() else []
    problems += [f"log lines differ from this pass on {f}: use a new log"
                 for f in LINE_FIELDS if any(line.get(f) != fields[f] for line in lines)]
    return problems


def run(records: list[DevRecord], presented: dict[str, tuple[tuple[str, ...], tuple[str, ...]]], cfg: Config,
        k: int, client: Any, log_path: Path, project: str | None = None, sleep=time.sleep,
        variant: str = SCHEMA_VARIANT, prompt: str = PROMPT_ID) -> dict[str, Any]:
    """Send every record not yet done at sample 0, appending to log_path; stops and raises as closed_book.run_items.

    On a log with no ok line the first call runs alone, and the pass stops (rule first_call) unless it ends ok;
    an HTTP 4xx other than 429 stops the pass (rule client_error).
    """
    cfg = replace(cfg, prompt_id=prompt_id(k, variant, prompt))
    move_partial_line(log_path)
    schema = reply_schema(k, variant)
    first_alone = not (log_path.exists() and any(line.get("status") == "ok" for line in read_log(log_path)[0]))

    def task(record: DevRecord, sample: int, write) -> float:
        doc_ids, texts = presented[record.key]
        text = contents(record, texts, prompt)
        extra = {"type": record.type, "k": k, "schema_variant": variant, "presented_doc_ids": list(doc_ids),
                 "prompt_sha256": sha256(text)}
        return call(client, cfg, record.key, text, schema, sample, project, write, sleep, extra)

    return run_items([(r.key, 0, r) for r in todo(records, cfg, done_keys(log_path))], task, cfg, log_path,
                     first_alone=first_alone, stop_on_client_error=True)


def main(argv: list[str] | None = None) -> int:
    # Amendment A8: model, location and max_output_tokens are Config's own; thinking and temperature are not.
    d = Config(thinking_level="LOW", temperature=1.0)
    p = argparse.ArgumentParser(description="Cited Gemini pass over the dev rankings at one k and one model seed.",
                                epilog="exit status: 0 every key done and no stop; 1 the run stopped or could not "
                                       "start; 2 a command-line usage error; 3 one or more keys not done and no stop")
    p.add_argument("--k", type=int, default=PRIMARY_K, help="passages per prompt (default %(default)s)")
    p.add_argument("--schema-variant", choices=list(VARIANT_SUFFIX), default=SCHEMA_VARIANT,
                   help="reply schema; no_additional_properties adds -noap to the prompt id (default %(default)s)")
    p.add_argument("--prompt", choices=list(PROMPTS), default=PROMPT_ID,
                   help="instruction text; its id opens the prompt id (default %(default)s)")
    p.add_argument("--index-dir", type=Path, default=INDEX,
                   help="index directory; another than %(default)s is a scratch index with a manifest.json")
    p.add_argument("--ranking-log", type=Path, default=RANKING_LOG,
                   help="ranking log; the pass runs the dev records it holds (default %(default)s)")
    p.add_argument("--ranking-sha256", default=RANKING_PREFIX, help="expected ranking log sha256 prefix")
    p.add_argument("--documents-sha256", help="expected documents.jsonl sha256 prefix; required with a scratch index")
    p.add_argument("--scratch-manifest-sha256", help="expected manifest.json sha256 prefix of a scratch index")
    p.add_argument("--log", type=Path, help="default runs/<prompt id>-seed<model seed>.jsonl")
    p.add_argument("--samples", type=int, default=1, help="must be 1: one pass per model seed")
    p.add_argument("--dry-run", action="store_true", help="print planned calls and estimated cost; no client")
    p.add_argument("--model", default=d.model)
    p.add_argument("--location", default=d.location)
    p.add_argument("--temperature", type=float, default=d.temperature)
    p.add_argument("--model-seed", dest="seed", type=int, required=True,
                   help="generation seed sent to the API; required, dry runs included")
    p.add_argument("--thinking-level", choices=["default", *(x.value for x in types.ThinkingLevel)],
                   default=d.thinking_level)
    p.add_argument("--max-output-tokens", type=int, default=d.max_output_tokens)
    p.add_argument("--timeout-s", type=float, default=d.timeout_s)
    p.add_argument("--max-attempts", type=int, default=d.max_attempts)
    p.add_argument("--concurrency", type=int, default=d.concurrency, help=f"at most {MAX_CONCURRENCY}")
    p.add_argument("--budget-usd", type=float, default=None, help="required unless --dry-run")
    p.add_argument("--types", type=int, nargs="+", help="run only these golden types")
    p.add_argument("--limit-per-type", type=int, help="N records per type, by seeded shuffle")
    p.add_argument("--per-stratum", type=int, help="N records per answer-type stratum, expected-abstain rows a "
                                                   "stratum of their own, by seeded shuffle")
    p.add_argument("--seed", dest="subset_seed", type=int, default=0,
                   help="seed for --limit-per-type or --per-stratum")
    args = p.parse_args(argv)
    if args.per_stratum is not None:
        if args.types is not None or args.limit_per_type is not None:
            p.error("--per-stratum cannot be combined with --types or --limit-per-type")
        if args.per_stratum < 1:
            p.error(f"--per-stratum {args.per_stratum}: must be at least 1")
    if args.samples != 1:
        p.error(f"--samples {args.samples}: a cited pass runs sample 0 only; run one pass per model seed")
    if args.k < 1:
        p.error(f"--k {args.k}: k must be at least 1")
    if args.concurrency > MAX_CONCURRENCY:
        p.error(f"--concurrency {args.concurrency} is above the ceiling of {MAX_CONCURRENCY}")
    if args.budget_usd is None and not args.dry_run:
        print("cited_run: --budget-usd is required for a real run", file=sys.stderr)
        return 1
    variant, prompt = args.schema_variant, args.prompt
    cfg = Config(**{f: getattr(args, f) for f in asdict(d) if f != "prompt_id"},
                 prompt_id=prompt_id(args.k, variant, prompt))
    log = args.log or Path(f"runs/{cfg.prompt_id}-seed{cfg.seed}.jsonl")
    try:
        records, presented, hashes = load(args.k, prompt=prompt, index_dir=args.index_dir,
                                          ranking_log=args.ranking_log, ranking_prefix=args.ranking_sha256,
                                          documents_prefix=args.documents_sha256,
                                          scratch_manifest_prefix=args.scratch_manifest_sha256)
        chosen, selection = (select_strata(records, args.per_stratum, args.subset_seed) if args.per_stratum
                             else select_records(records, args.types, args.limit_per_type, args.subset_seed))
        planned = todo(chosen, cfg, done_keys(log))
        prior, recorded = prior_totals(log)
    except ValueError as e:
        print(f"cited_run: {e}", file=sys.stderr)
        return 1

    # Input tokens are assumed to be characters / 4 plus the schema's; the API's count_tokens would give exact counts.
    every = [contents(r, presented[r.key][1], prompt) for r in records]
    est, ceiling, per_call = estimate([contents(r, presented[r.key][1], prompt) for r in planned], every, args.k,
                                      cfg.max_output_tokens, variant)
    # Calls already in flight when the gate trips can each cost up to the per-call ceiling.
    in_flight = min(cfg.concurrency, len(planned))
    total = preflight_total(est, per_call, cfg.concurrency, len(planned))
    spent = log_spend(log)
    print(f"prior total recomputed {prior:.6f}, recorded {recorded:.6f}, delta {prior - recorded:.6f}")
    problems = []
    if prior < recorded - PRIOR_TOLERANCE_USD:
        problems.append(f"prior total recomputed {prior:.6f} is more than {PRIOR_TOLERANCE_USD} below the recorded "
                        f"{recorded:.6f}")
    if git("status", "--porcelain"):
        problems.append("tree is dirty")
    fields = manifest(cfg, args.k, selection, hashes, variant, prompt)
    problems += resume_problems(log, fields)
    preflight = f"pre-flight: estimate {est:.6f} + {in_flight} x per-call {per_call:.6f} = {total:.6f}"
    if cfg.budget_usd is None:
        remaining, preflight = None, f"{preflight}, no --budget-usd: would be refused"
    else:
        # The pass cap is what is left of the budget after the spend this log already holds.
        remaining = cfg.budget_usd - spent
        refused = preflight_refused(cfg.budget_usd, spent, total)
        preflight = (f"{preflight}, remaining {remaining:.6f} (budget {cfg.budget_usd} less {spent:.6f} spent in "
                     f"this log): {'would be refused' if refused else 'ok'}")
        if refused:
            problems.append(f"pre-flight: estimate + calls in flight {total:.6f} exceeds the remaining budget "
                            f"{remaining:.6f} (budget {cfg.budget_usd} less {spent:.6f} spent in this log)")
    print(preflight)

    if args.dry_run:
        for r in planned:
            print(f"{cfg.prompt_id}\t{r.key}\t0")
        for problem in problems:
            if not problem.startswith("pre-flight"):
                print(f"note: a real run would be refused: {problem}")
        if args.per_stratum:
            print(f"selected per stratum: {' '.join(f'{s}={n}' for s, n in selection['strata'].items())}")
        else:
            print(f"selected per type: {' '.join(f'{t}={n}' for t, n in sorted(Counter(r.type for r in chosen).items()))}")
        print(f"planned calls: {len(planned)}")
        print(f"schema tokens per call: {schema_tokens(args.k, variant):.2f} (sort_keys characters / 4)")
        print(f"assumed output tokens per call, thinking included: {ASSUMED_OUTPUT_TOKENS}")
        print(f"prices USD per million tokens: input {PRICES_USD_PER_M['input']}, output {PRICES_USD_PER_M['output']}")
        print(f"estimated cost USD: {est:.6f} (cap {cfg.budget_usd})")
        print(f"ceiling cost USD: {ceiling:.6f} (output at max_output_tokens {cfg.max_output_tokens})")
        print(f"per-call ceiling USD: {per_call:.6f} (largest prompt of all {len(records)} rows at k={args.k})")
        print(f"cap overshoot bound USD: {cfg.concurrency} x {per_call:.6f} = {cfg.concurrency * per_call:.6f}")
        print(f"minimum passing budget_usd: {minimum_budget(est, per_call, cfg.concurrency, len(planned), spent)}")
        print(f"config: {json.dumps(asdict(cfg))}")
        return 0

    if problems:
        for problem in problems:
            print(f"cited_run: refused: {problem}; prior total {prior:.6f}", file=sys.stderr)
        return 1
    if (made := make_client(cfg.location)) is None:
        print("cited_run: no project from GOOGLE_CLOUD_PROJECT, google.auth.default or quota_project_id",
              file=sys.stderr)
        return 1
    client, project = made
    n = create_manifest(log, fields | {"remaining_usd": remaining})
    # The done file is written however the pass ends, an interrupt included, so the ledger never loses a pass.
    try:
        try:
            summary, stopped = run(chosen, presented, replace(cfg, budget_usd=remaining), args.k, client, log,
                                   project, variant=variant, prompt=prompt), None
        except RunStopped as e:
            summary, stopped = e.summary, e
        status = f"stopped:{(summary['stop_rule'] or {}).get('rule')}" if stopped else "complete"
        print(json.dumps(summary))
        code = 1 if stopped else 3 if summary["failed_keys"] else 0
        if stopped:
            print(f"cited_run: stopped: {stopped}", file=sys.stderr)
        print(f"cited_run: summary exit={code} planned={summary['planned']} failed={summary['failed_keys']} "
              f"stop={(summary['stop_rule'] or {}).get('rule', 'none')}", file=sys.stderr)
        return code
    except BaseException as e:
        status = f"failed:{type(e).__name__}"
        raise
    finally:
        this_run = log_spend(log) - spent
        with (log.parent / f"{log.stem}.manifest-{n}.done.json").open("x", encoding="utf-8") as f:
            f.write(json.dumps({"status": status, "this_run_usd": this_run, "prior_total_usd": prior,
                                "cumulative_usd": prior + this_run}, indent=2) + "\n")
        print(f"cumulative estimated spend USD: {prior:.6f} + {this_run:.6f} = {prior + this_run:.6f}")


if __name__ == "__main__":
    sys.exit(main())
