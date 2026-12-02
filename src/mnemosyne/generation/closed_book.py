"""Closed-book Gemini runs over the dev golden split, logged one JSON line per attempt.

Each (prompt id, question id, sample) is sent with no retrieved context. Calls run in a bounded thread pool;
429, 5xx, timeouts and transport errors are retried with exponential backoff and full jitter, nothing else is;
any other exception, including one raised while reading a billed reply (whose cost still counts), is logged and
stops the run. A key (prompt id, thinking setting, temperature, question id,
sample) with an ok or blocked line in the log is skipped, so an interrupted run
resumes by re-running the same command. Each real run writes the next <log stem>.manifest-<n>.json beside its
log. A key that exhausts its attempts is logged, listed in the summary's exhausted_keys and left for a resume, and
the run goes on; failed_keys counts every key, exhausted or not, that ended this run without an ok or blocked
line. A run stops after MAX_CONSECUTIVE_FAILURES failed attempts in a row, when more than MAX_429_IN_WINDOW
of the last WINDOW_429 attempts were 429s, or at the budget cap. The running cost is
estimated from usage metadata at the assumed prices in PRICES_USD_PER_M, and no new call starts once it exceeds
the budget cap. Only dev-split records are accepted. Error text is redacted as in scripts/smoke_gemini.py and
the project id is never logged.

Usage:
    PYTHONPATH=src .venv/bin/python -m mnemosyne.generation.closed_book --prompt-id abstain-v1 --dry-run
"""

import argparse
import datetime
import hashlib
import itertools
import json
import os
import random
import re
import subprocess
import sys
import threading
import time
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import google.auth
import httpx
import httpx2
from google import genai
from google.genai import errors, types
from google.genai._gaos.lib.compat_errors import APIConnectionError, APITimeoutError

from mnemosyne.eval.golden import read_jsonl, read_log

DEV = Path("data/golden/dev.jsonl")
LOG = Path("runs/closed-book.jsonl")
# USD per million tokens; thinking tokens are billed as output. At these prices the logged usage of the smoke,
# probe and pilot runs matches the billed input and output SKU costs.
PRICES_USD_PER_M = {"input": 1.50, "output": 7.50}
# Dry-run output tokens per call, thinking included: the nearest-rank p90 of candidate + thinking tokens over the
# 12 calls in the Gemini smoke-test log (688), rounded up to the next hundred.
ASSUMED_OUTPUT_TOKENS = 700
# Dry-run input tokens per call are max(characters / 4, this): the median prompt_tokens over the 12 calls in
# the Gemini smoke-test log, since characters / 4 undercounts these short prompts.
MIN_INPUT_TOKENS = 210.5
MAX_CONCURRENCY = 8
# Attempts count in completion order; an ok or blocked attempt resets the failure run.
MAX_CONSECUTIVE_FAILURES = 15
WINDOW_429 = 40
MAX_429_IN_WINDOW = 10
FAILED_LIST_CAP = 50
BACKOFF_BASE_S = 2.0
BACKOFF_CAP_S = 60.0
# The SDK's sync transport is httpx; httpx2 is its optional transport and APITimeoutError its own timeout error.
TIMEOUTS = (TimeoutError, httpx.TimeoutException, httpx2.TimeoutException, APITimeoutError)
# Connection failures below HTTP (connect, read, write, remote protocol) are retried like timeouts.
TRANSPORT_ERRORS = (httpx.TransportError, httpx2.TransportError, APIConnectionError)
USAGE_FIELDS = {"prompt_tokens": "prompt_token_count", "candidate_tokens": "candidates_token_count",
                "thought_tokens": "thoughts_token_count", "total_tokens": "total_token_count",
                "cached_tokens": "cached_content_token_count"}

ANSWER = {"anyOf": [{"type": "string"}, {"type": "array", "items": {"type": "string"}}, {"type": "object"}]}
SCHEMA = {"type": "object", "properties": {"answer": ANSWER, "abstain": {"type": "boolean"}},
          "required": ["answer", "abstain"]}
ANSWER_ONLY_SCHEMA = {"type": "object", "properties": {"answer": ANSWER}, "required": ["answer"]}
PROMPTS = {
    "smoke-v0": (
        "Answer the question from your own knowledge; no documents are provided. "
        "If you do not know the answer, or the question refers to something that does not "
        "exist, set abstain to true. Reply only with JSON matching the schema.\n\n"
        "Question: {question}",
        SCHEMA,
    ),
    "abstain-v1": (
        "You are answering from memory only; no documents are provided. Give the most precise answer you can. "
        "Set abstain to true only if you have no basis for an answer, or the question refers to an identifier or "
        "record that you believe does not exist. If you have partial knowledge, give your best answer and set "
        "abstain to false. Reply only with JSON matching the schema.\n\nQuestion: {question}",
        SCHEMA,
    ),
    "forced-v1": (
        "You are answering from memory only; no documents are provided. Always give a single best answer, even if "
        "you are unsure; do not decline and do not say that you do not know. Reply only with JSON matching the "
        "schema.\n\nQuestion: {question}",
        ANSWER_ONLY_SCHEMA,
    ),
}


class RunStopped(RuntimeError):
    def __init__(self, message: str, summary: dict[str, Any]):
        super().__init__(message)
        self.summary = summary


class BudgetExceeded(RunStopped):
    pass


@dataclass
class Config:
    model: str = "gemini-3.8-flash"
    location: str = "global"
    temperature: float = 0.0
    # Sample s is sent with seed + s, so repeated samples differ only when the temperature allows it.
    seed: int | None = None
    # "default" sends no thinking_config, so the model's own default applies.
    thinking_level: str = "default"
    max_output_tokens: int = 8192
    timeout_s: float = 150.0
    max_attempts: int = 4
    concurrency: int = 4
    # No default: a real run must name its cap.
    budget_usd: float | None = None
    prompt_id: str = "abstain-v1"


def redact(text: str, project: str | None) -> str:
    """Remove the project id, resource paths, email addresses and bearer tokens from text."""
    if project:
        text = text.replace(project, "<project>")
    text = re.sub(r"projects/[^/\s\"']+", "projects/<redacted>", text)
    text = re.sub(r"[\w.+-]+@[\w-]+(\.[\w-]+)+", "<email>", text)
    return re.sub(r"ya29\.[\w.-]+", "<token>", text)


def cost_usd(usage: Any) -> float:
    """Estimated cost of one response; missing token counts count as zero."""
    if usage is None:
        return 0.0
    output = (usage.candidates_token_count or 0) + (usage.thoughts_token_count or 0)
    return ((usage.prompt_token_count or 0) * PRICES_USD_PER_M["input"]
            + output * PRICES_USD_PER_M["output"]) / 1e6


def generate_config(cfg: Config, sample: int, schema: dict[str, Any]) -> types.GenerateContentConfig:
    return types.GenerateContentConfig(
        temperature=cfg.temperature,
        seed=None if cfg.seed is None else cfg.seed + sample,
        max_output_tokens=cfg.max_output_tokens,
        response_mime_type="application/json",
        response_json_schema=schema,
        thinking_config=(None if cfg.thinking_level == "default"
                         else types.ThinkingConfig(thinking_level=cfg.thinking_level)),
        http_options=types.HttpOptions(timeout=int(cfg.timeout_s * 1000)),
    )


def done_keys(log_path: Path) -> set[tuple[str, str, float, str, int]]:
    """(prompt id, thinking setting, temperature, qid, sample) of every ok or blocked line in the log.

    A partial final line is not read, so its key is not done. Any other line that is not JSON raises ValueError.
    """
    if not log_path.exists():
        return set()
    # A billed reply, ok or blocked, is one sample and is not retried, whatever its finish or block reason.
    return {(r["prompt_id"], r["thinking_level"], r["temperature"], r["qid"], r["sample"])
            for r in read_log(log_path)[0] if r["status"] in ("ok", "blocked")}


def move_partial_line(log_path: Path) -> None:
    """Copy a partial final line to a sidecar beside the log, then truncate the log to its last complete line.

    A complete last line with no newline gets one, so the next record starts on its own line.
    """
    if not log_path.exists() or not (data := log_path.read_bytes()) or data.endswith(b"\n"):
        return
    if (n := read_log(log_path)[1]) is None:
        with log_path.open("ab") as f:
            f.write(b"\n")
        print(f"closed_book: newline added after the last line of {log_path}", file=sys.stderr)
        return
    keep = data.rfind(b"\n") + 1
    stamp = datetime.datetime.now(datetime.UTC).strftime("%Y%m%dT%H%M%SZ")
    # The fragment is written out before the log is cut, so it is never lost; a suffix keeps names unique.
    for k in itertools.count():
        sidecar = log_path.with_name(f"{log_path.name}.partial-line{n}-{stamp}{f'-{k}' if k else ''}.txt")
        try:
            with sidecar.open("xb") as f:
                f.write(data[keep:])
            break
        except FileExistsError:
            continue
    with log_path.open("r+b") as f:
        f.truncate(keep)
    print(f"closed_book: partial final line {n} of {log_path} moved to {sidecar.name}", file=sys.stderr)


def git(*args: str) -> bytes:
    return subprocess.run(["git", *args], check=True, capture_output=True).stdout


def manifest(dev_path: Path, records: list[dict[str, Any]], cfg: Config, samples: int) -> dict[str, Any]:
    """What a run's results depend on: inputs, prompt, config and the source tree, run from the repo root."""
    text, schema = PROMPTS[cfg.prompt_id]
    tree = hashlib.sha256(git("diff", "HEAD", "--binary"))
    # Untracked files under src/ and scripts/ are hashed by path and content, so a dirty tree is identifiable.
    for name in sorted(git("ls-files", "-z", "--others", "--exclude-standard", "--", "src", "scripts").split(b"\0")):
        if name:
            tree.update(name + b"\0" + Path(name.decode()).read_bytes())
    return {
        "dev_sha256": hashlib.sha256(dev_path.read_bytes()).hexdigest(),
        "qids": [r["id"] for r in records],
        "per_type": {str(t): n for t, n in sorted(Counter(r["type"] for r in records).items())},
        "samples": samples,
        "seeds": None if cfg.seed is None else [cfg.seed + s for s in range(samples)],
        "prompt_id": cfg.prompt_id,
        "prompt_sha256": hashlib.sha256(json.dumps([text, schema], sort_keys=True).encode()).hexdigest(),
        "config": asdict(cfg),
        "model": cfg.model,
        "git_head": git("rev-parse", "HEAD").decode().strip(),
        "dirty": bool(git("status", "--porcelain")),
        "dirty_sha256": tree.hexdigest(),
    }


def require_dev(records: list[dict[str, Any]]) -> None:
    if bad := [r.get("id") for r in records if r.get("split") != "dev"]:
        raise ValueError(f"closed-book runs take dev-split records only; {len(bad)} are not dev, first {bad[0]}")


def select_subset(records: list[dict[str, Any]], per_type: int, seed: int) -> list[dict[str, Any]]:
    """per_type records of each golden type, by a seeded shuffle of that type's sorted ids; file order kept."""
    require_dev(records)
    chosen = set(select_keys([(r["id"], r["type"]) for r in records], per_type, seed))
    return [r for r in records if r["id"] in chosen]


def select_keys(pairs: list[tuple[str, Any]], per_type: int, seed: int) -> list[str]:
    """per_type keys of each type from (key, type) pairs, by a seeded shuffle of that type's sorted keys; input
    order kept."""
    by_type = defaultdict(list)
    for key, type_ in pairs:
        by_type[type_].append(key)
    chosen = set()
    for type_, keys in sorted(by_type.items()):
        if len(keys) < per_type:
            raise ValueError(f"type {type_} has {len(keys)} dev records, fewer than {per_type}")
        keys = sorted(keys)
        random.Random(seed).shuffle(keys)
        chosen |= set(keys[:per_type])
    return [key for key, _ in pairs if key in chosen]


def enum_name(value: Any) -> str | None:
    """Enum member name (or the plain value) as a string, so log lines stay JSON."""
    return None if value is None else str(getattr(value, "name", value))


def plan(records: list[dict[str, Any]], cfg: Config, samples: int,
         done: set[tuple[str, str, float, str, int]]) -> list[tuple[dict[str, Any], int]]:
    """(record, sample) pairs still to run. Raises on any record outside the dev split."""
    require_dev(records)
    if cfg.prompt_id not in PROMPTS:
        raise ValueError(f"unknown prompt id {cfg.prompt_id}; known: {', '.join(PROMPTS)}")
    key = (cfg.prompt_id, cfg.thinking_level, cfg.temperature)
    return [(r, s) for r in records for s in range(samples) if (*key, r["id"], s) not in done]


def call(client: Any, cfg: Config, key: str, contents: str, schema: dict[str, Any], sample: int,
         project: str | None, write, sleep, extra: dict[str, Any] | None = None) -> float:
    """Send contents with retries, write one log line per attempt with key as its qid, and return the estimated cost.

    The fields of extra, when there are any, are added to every attempt line; an extra field that would replace
    a base line field raises ValueError, naming the fields, before any request.
    """
    config = generate_config(cfg, sample, schema)
    spent = 0.0
    for attempt in range(1, cfg.max_attempts + 1):
        line = {"utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
                "prompt_id": cfg.prompt_id, "qid": key, "sample": sample, "attempt": attempt,
                "model": cfg.model, "location": cfg.location, "seed": config.seed, "temperature": cfg.temperature,
                "thinking_level": cfg.thinking_level, "max_output_tokens": cfg.max_output_tokens}
        if extra:
            if overlap := sorted(line.keys() & extra.keys()):
                raise ValueError(f"extra overlaps log line fields: {', '.join(overlap)}")
            line |= extra
        start = time.monotonic()
        try:
            response = client.models.generate_content(model=cfg.model, contents=contents, config=config)
        except (errors.APIError, *TIMEOUTS, *TRANSPORT_ERRORS) as e:
            code = getattr(e, "code", None)
            retryable = isinstance(e, TIMEOUTS + TRANSPORT_ERRORS) or code == 429 or 500 <= (code or 0) < 600
            write(line | {"status": "error", "latency_s": round(time.monotonic() - start, 3),
                          "error_class": type(e).__name__, "error_code": code,
                          "error_status": getattr(e, "status", None), "error": redact(str(e), project),
                          "retryable": retryable,
                          "usage_present": isinstance(getattr(e, "details", None), dict)
                          and "usageMetadata" in e.details})
            if not retryable or attempt == cfg.max_attempts:
                return spent
            sleep(random.uniform(0, min(BACKOFF_CAP_S, BACKOFF_BASE_S * 2 ** (attempt - 1))))
            continue
        except Exception as e:
            # Anything else is logged and stops the run (see write) instead of escaping from the worker.
            write(line | {"status": "error", "latency_s": round(time.monotonic() - start, 3),
                          "error_class": type(e).__name__, "error_code": None, "error_status": None,
                          "error": redact(str(e), project), "retryable": False, "usage_present": False})
            return spent
        # The reply is billed, so whatever raises from here on is logged once as a non-retryable error and the
        # cost still counts; the key stays out of done_keys, so a resume sends it again.
        usage, cost, cost_read, failure = None, 0.0, False, None
        try:
            usage = response.usage_metadata
            cost, cost_read = cost_usd(usage), True
        except Exception as e:
            failure = e
        spent += cost
        tokens = {}
        for key, attr in USAGE_FIELDS.items():
            try:
                tokens[key] = getattr(usage, attr, None)
            except Exception:
                tokens[key] = None
        if failure is None:
            try:
                feedback = response.prompt_feedback
                block = feedback.block_reason if feedback else None
                write(line | {
                    "status": "blocked" if block else "ok",
                    "latency_s": round(time.monotonic() - start, 3),
                    "model_version": response.model_version,
                    "finish_reason": enum_name(response.candidates[0].finish_reason) if response.candidates else None,
                    "block_reason": enum_name(block),
                    **tokens,
                    "cost_usd": cost, "usage_present": usage is not None, "error_class": None, "text": response.text,
                })
                return spent
            except Exception as e:
                failure = e
        write(line | {"status": "error", "latency_s": round(time.monotonic() - start, 3),
                      "error_class": type(failure).__name__, "error_code": None, "error_status": None,
                      "error": redact(str(failure), project), "retryable": False, **tokens,
                      "cost_usd": cost, "cost_read": cost_read, "usage_present": usage is not None})
        return spent
    return spent


def run(records: list[dict[str, Any]], cfg: Config, client: Any, log_path: Path, samples: int = 1,
        project: str | None = None, sleep=time.sleep) -> dict[str, Any]:
    """Run every planned call, appending to log_path; raises RunStopped (BudgetExceeded at the cap) on a stop rule.

    Retries that the backoff resolves are counted in the summary but do not stop the run.
    """
    if cfg.budget_usd is None:
        raise ValueError("budget_usd is required for a real run")
    move_partial_line(log_path)
    todo = plan(records, cfg, samples, done_keys(log_path))
    text, schema = PROMPTS[cfg.prompt_id]

    def task(record: dict[str, Any], sample: int, write) -> float:
        return call(client, cfg, record["id"], text.format(question=record["question"]), schema, sample,
                    project, write, sleep)

    return run_items([(r["id"], s, r) for r, s in todo], task, cfg, log_path)


def run_items(todo: list[tuple[str, int, Any]], task, cfg: Config, log_path: Path, first_alone: bool = False,
              stop_on_client_error: bool = False) -> dict[str, Any]:
    """Run task(item, sample, write) for each (key, sample, item), appending its lines to log_path through write.

    task returns the item's estimated cost, and its lines carry key as their qid. The stop rules, budget cap and
    summary are those of run, which raises as this does. With first_alone the first item runs before any other
    starts, and the run stops (rule first_call) unless it ends with an ok line. With stop_on_client_error an HTTP
    4xx other than 429 stops the run (rule client_error).
    """
    if cfg.budget_usd is None:
        raise ValueError("budget_usd is required for a real run")
    lock, gate = threading.Lock(), threading.BoundedSemaphore(cfg.concurrency)
    state = {"cost": 0.0, "submitted": 0, "attempts": 0, "retries": 0, "n429": 0, "n504": 0, "no_usage": 0,
             "stop": None, "stop_rule": None, "failed_run": 0, "exhausted": [], "last": {}, "failed": 0,
             "failed_list": [], "ended": None}
    recent_429 = deque(maxlen=WINDOW_429)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log, ThreadPoolExecutor(cfg.concurrency) as pool:
        def write(line: dict[str, Any]) -> None:
            with lock:
                log.write(json.dumps(line) + "\n")
                log.flush()
                state["attempts"] += 1
                state["retries"] += line["attempt"] > 1
                state["no_usage"] += not line["usage_present"]
                state["last"][line["qid"], line["sample"]] = line
                state["n429"] += line.get("error_code") == 429
                state["n504"] += line.get("error_code") == 504
                if line["status"] == "error" and line["retryable"] and line["attempt"] == cfg.max_attempts:
                    # Not done, so a resume sends it again.
                    state["exhausted"].append([line["qid"], line["sample"]])
                    print(f"closed_book: {line['qid']} sample {line['sample']} exhausted {cfg.max_attempts} attempts",
                          file=sys.stderr)
                # Only an exception outside the API's errors is non-retryable with no HTTP code.
                if line["status"] == "error" and not line["retryable"] and line["error_code"] is None and not state["stop"]:
                    state["stop"] = f"{line['qid']} failed with {line['error_class']}: {line['error']}"
                    state["stop_rule"] = {"rule": "non_retryable_error", "value": line["error_class"]}
                code = line.get("error_code") or 0
                if stop_on_client_error and 400 <= code < 500 and code != 429 and not state["stop"]:
                    state["stop"] = f"a call failed with HTTP {code}"
                    state["stop_rule"] = {"rule": "client_error", "value": code}
                state["failed_run"] = state["failed_run"] + 1 if line["status"] == "error" else 0
                recent_429.append(line.get("error_code") == 429)
                in_window = sum(recent_429)
                if not state["stop"] and state["failed_run"] >= MAX_CONSECUTIVE_FAILURES:
                    state["stop"] = f"{state['failed_run']} consecutive failed attempts"
                    state["stop_rule"] = {"rule": "consecutive_failures", "value": state["failed_run"]}
                if not state["stop"] and in_window > MAX_429_IN_WINDOW:
                    state["stop"] = (f"{in_window} 429s in the last {len(recent_429)} attempts, "
                                     f"more than {MAX_429_IN_WINDOW}")
                    state["stop_rule"] = {"rule": "429_window", "value": in_window}

        def guarded(key: str, sample: int, item: Any) -> None:
            try:
                cost = task(item, sample, write)
                with lock:
                    state["cost"] += cost
                    # Set as soon as spend passes the cap, so a stop rule that fires later does not replace it.
                    if state["cost"] > cfg.budget_usd and not state["stop"]:
                        state["stop"] = "budget"
                        state["stop_rule"] = {"rule": "budget", "value": None}
            except Exception as e:
                # Recorded as a stop so run() ends with its summary; the message is not logged, as it may hold secrets.
                with lock:
                    if not state["stop"]:
                        state["stop"] = f"{key} raised {type(e).__name__} in its worker"
                        state["stop_rule"] = {"rule": "non_retryable_error", "value": type(e).__name__}
            finally:
                with lock:
                    # A key not ended by an ok or blocked line is failed, whatever the cause; a resume sends it again.
                    line = state["last"].pop((key, sample), None)
                    state["ended"] = None if line is None else line["status"]
                    if line is None or line["status"] == "error":
                        state["failed"] += 1
                        if len(state["failed_list"]) < FAILED_LIST_CAP:
                            reason = ("no line" if line is None else "exhausted" if line["retryable"]
                                      else f"{line['error_class']} {line['error_code']}")
                            state["failed_list"].append([key, sample, reason])
                gate.release()

        futures = []
        for key, sample, item in todo:
            # The gate bounds in-flight calls, so a stop (the budget included) is seen before each start.
            gate.acquire()
            if state["stop"]:
                gate.release()
                break
            futures.append(pool.submit(guarded, key, sample, item))
            state["submitted"] += 1
            if first_alone and len(futures) == 1:
                futures[0].result()
                if state["ended"] != "ok" and not state["stop"]:
                    state["stop"] = "the first call did not end with an ok line"
                    state["stop_rule"] = {"rule": "first_call", "value": state["ended"]}
        for f in futures:
            f.result()
    budget = state["stop"] == "budget"
    if budget:
        state["stop_rule"]["value"] = round(state["cost"], 6)
    summary = {"planned": len(todo), "submitted": state["submitted"], "cost_usd": round(state["cost"], 6),
               "attempts": state["attempts"], "retries": state["retries"], "n429": state["n429"],
               "n504": state["n504"], "attempts_without_usage": state["no_usage"],
               "exhausted_keys": state["exhausted"], "failed_keys": state["failed"],
               "failed_key_list": state["failed_list"], "stop_rule": state["stop_rule"]}
    if budget:
        raise BudgetExceeded(f"estimated spend {state['cost']:.4f} USD exceeds cap {cfg.budget_usd} USD: {summary}",
                             summary)
    if state["stop"]:
        raise RunStopped(f"{state['stop']}: {summary}", summary)
    return summary


def dry_run_cost(per_call_in: list[float], max_output_tokens: int) -> tuple[float, float, float]:
    """(estimate, ceiling, per-call ceiling) in USD for calls with these input token estimates.

    The estimate assumes ASSUMED_OUTPUT_TOKENS per call; the ceilings assume max_output_tokens. With no calls the
    per-call ceiling takes MIN_INPUT_TOKENS as its input.
    """
    in_tokens = sum(per_call_in)
    price_in, price_out = PRICES_USD_PER_M["input"], PRICES_USD_PER_M["output"]
    estimate = (in_tokens * price_in + len(per_call_in) * ASSUMED_OUTPUT_TOKENS * price_out) / 1e6
    ceiling = (in_tokens * price_in + len(per_call_in) * max_output_tokens * price_out) / 1e6
    per_call = (max(per_call_in, default=MIN_INPUT_TOKENS) * price_in + max_output_tokens * price_out) / 1e6
    return estimate, ceiling, per_call


def create_manifest(log_path: Path, fields: dict[str, Any]) -> int:
    """Write fields as the next <log stem>.manifest-<n>.json beside log_path and return n."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    # Only <stem>.manifest-<n>.json counts: a cited pass's <stem>.manifest-<n>.done.json also matches the glob.
    index = 1 + sum(1 for p in log_path.parent.glob(f"{log_path.stem}.manifest-*.json")
                    if re.fullmatch(rf"{re.escape(log_path.stem)}\.manifest-\d+\.json", p.name))
    # Mode "x": an earlier run's manifest is never overwritten.
    with (log_path.parent / f"{log_path.stem}.manifest-{index}.json").open("x", encoding="utf-8") as f:
        f.write(json.dumps(fields, indent=2) + "\n")
    return index


def make_client(location: str) -> tuple[Any, str] | None:
    """(Vertex AI client, project id) from application default credentials, or None when no project is found.

    The project is GOOGLE_CLOUD_PROJECT, else the one google.auth.default gives, else the credentials' quota project.
    """
    credentials, default_project = google.auth.default(scopes=["https://www.googleapis.com/auth/cloud-platform"])
    project = os.environ.get("GOOGLE_CLOUD_PROJECT") or default_project or getattr(credentials, "quota_project_id", None)
    if not project:
        return None
    return genai.Client(vertexai=True, project=project, location=location, credentials=credentials), project


def main(argv: list[str] | None = None) -> int:
    d = Config()
    p = argparse.ArgumentParser(description="Closed-book Gemini run over the dev golden split.",
                                epilog="exit status: 0 the run completed with every key done and no stop; 1 the run "
                                       "stopped (a stop rule or the budget cap), even with keys not done, or the run "
                                       "could not start (a config error, a non-dev record, no --budget-usd or no "
                                       "project); 2 a command-line usage error; 3 the run completed with one or more "
                                       "keys not done and no stop")
    p.add_argument("--dev", type=Path, default=DEV)
    p.add_argument("--log", type=Path, default=LOG)
    p.add_argument("--samples", type=int, default=1)
    p.add_argument("--dry-run", action="store_true", help="print planned calls and estimated cost; no client")
    p.add_argument("--model", default=d.model)
    p.add_argument("--location", default=d.location)
    p.add_argument("--temperature", type=float, default=d.temperature)
    p.add_argument("--model-seed", dest="seed", type=int, default=d.seed, help="generation seed sent to the API")
    p.add_argument("--thinking-level", choices=["default", *(x.value for x in types.ThinkingLevel)],
                   default=d.thinking_level)
    p.add_argument("--max-output-tokens", type=int, default=d.max_output_tokens)
    p.add_argument("--timeout-s", type=float, default=d.timeout_s,
                   help="per-call timeout in seconds (default %(default)s)")
    p.add_argument("--max-attempts", type=int, default=d.max_attempts,
                   help="attempts per key before it is left for a resume (default %(default)s)")
    p.add_argument("--concurrency", type=int, default=d.concurrency, help=f"at most {MAX_CONCURRENCY}")
    p.add_argument("--budget-usd", type=float, default=None,
                   help="required unless --dry-run; checked after each call, so calls in flight then can pass it by "
                        "at most concurrency x the per-call ceiling (output at max_output_tokens)")
    pick = p.add_mutually_exclusive_group()
    pick.add_argument("--limit-per-type", type=int, help="N dev questions per golden type, by seeded shuffle")
    pick.add_argument("--qids-file", type=Path, help="run exactly the dev qids listed, one per line")
    p.add_argument("--seed", dest="subset_seed", type=int, default=0, help="seed for --limit-per-type")
    p.add_argument("--prompt-id", choices=list(PROMPTS), default=d.prompt_id)
    args = p.parse_args(argv)
    if args.budget_usd is None and not args.dry_run:
        print("closed_book: --budget-usd is required for a real run", file=sys.stderr)
        return 1
    if args.concurrency > MAX_CONCURRENCY:
        p.error(f"--concurrency {args.concurrency} is above the ceiling of {MAX_CONCURRENCY}")
    cfg = Config(**{k: getattr(args, k) for k in asdict(d)})
    try:
        records = read_jsonl(args.dev)
        if args.limit_per_type is not None:
            records = select_subset(records, args.limit_per_type, args.subset_seed)
        if args.qids_file is not None:
            wanted = {q.strip() for q in args.qids_file.read_text().splitlines() if q.strip()}
            if unknown := sorted(wanted - {r["id"] for r in records}):
                p.error(f"unknown dev qids: {' '.join(unknown)}")
            records = [r for r in records if r["id"] in wanted]
        done = done_keys(args.log)
        todo = plan(records, cfg, args.samples, done)
    except ValueError as e:
        print(f"closed_book: {e}", file=sys.stderr)
        return 1

    if args.dry_run:
        for record, sample in todo:
            print(f"{cfg.prompt_id}\t{record['id']}\t{sample}")
        # shortcut: input tokens are max(characters / 4, the smoke-log median MIN_INPUT_TOKENS) per call; use the
        # API's count_tokens if that needs tightening.
        per_call_in = [max(len(PROMPTS[cfg.prompt_id][0].format(question=r["question"])) / 4, MIN_INPUT_TOKENS)
                       for r, _ in todo]
        in_tokens = sum(per_call_in)
        price_in, price_out = PRICES_USD_PER_M["input"], PRICES_USD_PER_M["output"]
        estimate, ceiling, per_call = dry_run_cost(per_call_in, cfg.max_output_tokens)
        per_type = Counter(r["type"] for r in records)
        print(f"selected per type: {' '.join(f'{t}={n}' for t, n in sorted(per_type.items()))}")
        print(f"planned calls: {len(todo)}")
        print(f"assumed input tokens per call: {in_tokens / len(todo) if todo else 0:.1f} (max of characters / 4 and {MIN_INPUT_TOKENS})")
        print(f"assumed output tokens per call, thinking included: {ASSUMED_OUTPUT_TOKENS}")
        print(f"prices USD per million tokens: input {price_in}, output {price_out}")
        print(f"estimated cost USD: {estimate:.4f} (cap {cfg.budget_usd})")
        print(f"ceiling cost USD: {ceiling:.4f} (output at max_output_tokens {cfg.max_output_tokens})")
        print(f"cap overshoot bound USD: {cfg.concurrency} x {per_call:.4f} = {cfg.concurrency * per_call:.4f} "
              "(calls in flight when the cap is passed, output at max_output_tokens)")
        print(f"config: {json.dumps(asdict(cfg))}")
        return 0

    if (made := make_client(cfg.location)) is None:
        print("closed_book: no project from GOOGLE_CLOUD_PROJECT, google.auth.default or quota_project_id",
              file=sys.stderr)
        return 1
    client, project = made
    create_manifest(args.log, manifest(args.dev, records, cfg, args.samples))
    try:
        summary, stopped = run(records, cfg, client, args.log, args.samples, project), None
    except RunStopped as e:
        summary, stopped = e.summary, e
    print(json.dumps(summary))
    print(f"attempts without usage: {summary['attempts_without_usage']}")
    code = 1 if stopped else 3 if summary["failed_keys"] else 0
    if stopped:
        print(f"closed_book: stopped: {stopped}", file=sys.stderr)
    # Last on stderr, so a wrapper can read the outcome from the final line.
    print(f"closed_book: summary exit={code} planned={summary['planned']} done={len(done_keys(args.log) - done)} "
          f"exhausted={len(summary['exhausted_keys'])} failed={summary['failed_keys']} "
          f"stop={(summary['stop_rule'] or {}).get('rule', 'none')}",
          file=sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main())
