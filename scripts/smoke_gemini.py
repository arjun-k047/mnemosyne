"""Smoke-test Gemini on Vertex AI with Application Default credentials, closed-book.

Sends ten dev-split golden questions (two each of types 1, 3, 4, 5 and 7) to the model
with no retrieved context, at temperature 0, asking for JSON of the form
``{"answer": <string | array | object>, "abstain": <boolean>}``. Two further calls repeat
the first question with a fixed ``seed`` to show whether the API accepts a seed and
whether the outputs match.

The project comes from ``GOOGLE_CLOUD_PROJECT``, else ``google.auth.default()``, else the
credentials' ``quota_project_id``, and is never printed or logged; error
text is redacted before it is printed or logged. The ``global`` location is tried first
and ``us-central1`` only when the first call fails with a not-found or unavailable error.
No call is retried except that location fallback, and the run stops at the first
authentication, permission or quota error. At most 14 calls are made.

Exits 1 on any fatal stop (authentication, permission, billing or quota error, or the
first question failing at every location), with an unexpected exception's traceback
giving the interpreter's own exit 1, and 0 on a run that completes.

One JSON line per call goes to ``smoke-gemini.jsonl`` in the local run-log directory (overwritten each run).

Usage:
    .venv/bin/python scripts/smoke_gemini.py
"""

import datetime
import json
import os
import re
import sys
import time
from collections.abc import Mapping
from pathlib import Path

import google.auth
import google.auth.exceptions
from google import genai
from google.genai import errors, types

MODEL = "gemini-3.8-flash"
LOCATIONS = ("global", "us-central1")
DEV = Path("data/golden/dev.jsonl")
LOG = Path("runs/smoke-gemini.jsonl")
TYPES = (1, 3, 4, 5, 7)
PER_TYPE = 2
SEED = 1234
MAX_CALLS = 14

SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {
            "anyOf": [
                {"type": "string"},
                {"type": "array", "items": {"type": "string"}},
                {"type": "object"},
            ]
        },
        "abstain": {"type": "boolean"},
    },
    "required": ["answer", "abstain"],
}

PROMPT = (
    "Answer the question from your own knowledge; no documents are provided. "
    "If you do not know the answer, or the question refers to something that does not "
    "exist, set abstain to true. Reply only with JSON matching the schema.\n\n"
    "Question: {question}"
)

# 401/403 are authentication or permission failures, 429 is quota: retrying cannot help.
FATAL_CODES = {401, 403, 429}
FALLBACK_STATUSES = {"NOT_FOUND", "UNAVAILABLE"}


def redact(text: str, project: str | None) -> str:
    """Remove the project id, resource paths, email addresses and bearer tokens from text."""
    if project:
        text = text.replace(project, "<project>")
    text = re.sub(r"projects/[^/\s\"']+", "projects/<redacted>", text)
    text = re.sub(r"[\w.+-]+@[\w-]+(\.[\w-]+)+", "<email>", text)
    return re.sub(r"ya29\.[\w.-]+", "<token>", text)


def resolve_project(credentials: object, default_project: str | None, environ: Mapping[str, str]) -> str | None:
    """Return the project from GOOGLE_CLOUD_PROJECT, else google.auth.default, else the quota project.

    User credentials from a login carry ``quota_project_id`` even when no gcloud CLI is
    available to supply a default project.
    """
    return (
        environ.get("GOOGLE_CLOUD_PROJECT")
        or default_project
        or getattr(credentials, "quota_project_id", None)
        or None
    )


def pick_questions() -> list[dict]:
    """Return the first two dev questions of each type in TYPES, in file order."""
    rows = [json.loads(line) for line in DEV.read_text(encoding="utf-8").splitlines()]
    picked = []
    for t in TYPES:
        picked += [r for r in rows if r["type"] == t][:PER_TYPE]
    if len(picked) != PER_TYPE * len(TYPES) or any(r["split"] != "dev" for r in picked):
        sys.exit("smoke_gemini: could not pick ten dev-split questions")
    return picked


def parses(text: str | None) -> bool:
    """Return whether text is a JSON object with an ``answer`` and a boolean ``abstain``."""
    try:
        obj = json.loads(text or "")
    except json.JSONDecodeError:
        return False
    return isinstance(obj, dict) and "answer" in obj and isinstance(obj.get("abstain"), bool)


def main() -> int:
    try:
        credentials, default_project = google.auth.default(
            scopes=["https://www.googleapis.com/auth/cloud-platform"]
        )
    except google.auth.exceptions.DefaultCredentialsError as e:
        sys.exit(f"smoke_gemini: no Application Default credentials ({type(e).__name__})")
    project = resolve_project(credentials, default_project, os.environ)
    if not project:
        sys.exit(
            "smoke_gemini: no project from GOOGLE_CLOUD_PROJECT, google.auth.default "
            "or the credentials' quota_project_id"
        )

    questions = pick_questions()
    calls = 0
    location_index = 0
    LOG.parent.mkdir(exist_ok=True)
    log = LOG.open("w", encoding="utf-8")

    def call(question: dict, seed: int | None) -> tuple[str, Exception | None]:
        """Send one question, log the outcome, and return the response text or the error."""
        nonlocal calls
        calls += 1
        assert calls <= MAX_CALLS, "call cap exceeded"
        location = LOCATIONS[location_index]
        client = genai.Client(
            vertexai=True, project=project, location=location, credentials=credentials
        )
        config = types.GenerateContentConfig(
            temperature=0,
            seed=seed,
            response_mime_type="application/json",
            response_json_schema=SCHEMA,
        )
        record = {
            "utc": datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds"),
            "question_id": question["id"],
            "model": MODEL,
            "location": location,
            "seed": seed,
        }
        start = time.monotonic()
        try:
            response = client.models.generate_content(
                model=MODEL,
                contents=PROMPT.format(question=question["question"]),
                config=config,
            )
        except (errors.APIError, google.auth.exceptions.GoogleAuthError) as e:
            record |= {
                "status": "error",
                "latency_s": round(time.monotonic() - start, 3),
                "error_class": type(e).__name__,
                "error_code": getattr(e, "code", None),
                "error_status": getattr(e, "status", None),
                "error": redact(str(e), project),
            }
            log.write(json.dumps(record) + "\n")
            log.flush()
            return "", e
        usage = response.usage_metadata
        record |= {
            "status": "ok",
            "latency_s": round(time.monotonic() - start, 3),
            "model_version": response.model_version,
            "prompt_tokens": usage.prompt_token_count if usage else None,
            "candidate_tokens": usage.candidates_token_count if usage else None,
            "thinking_tokens": usage.thoughts_token_count if usage else None,
            "parsed": parses(response.text),
            "text": response.text,
        }
        log.write(json.dumps(record) + "\n")
        log.flush()
        return response.text or "", None

    def fatal(e: Exception | None) -> bool:
        """Report and return True for errors that end the run."""
        if e is None:
            return False
        if isinstance(e, google.auth.exceptions.GoogleAuthError) or e.code in FATAL_CODES:
            print(f"stopping: {type(e).__name__}: {redact(str(e), project)}")
            return True
        return False

    _, err = call(questions[0], None)
    if isinstance(err, errors.APIError) and err.status in FALLBACK_STATUSES:
        location_index = 1
        _, err = call(questions[0], None)
    if fatal(err):
        return 1
    if err is not None:
        print(f"stopping: first question failed at every location: {type(err).__name__}")
        return 1

    for question in questions[1:]:
        _, err = call(question, None)
        if fatal(err):
            return 1

    first, err = call(questions[0], SEED)
    if fatal(err):
        return 1
    if err is not None:
        print(f"seed rejected: {type(err).__name__} {err.code} {err.status}")
        return 0
    second, err = call(questions[0], SEED)
    if fatal(err):
        return 1
    print(f"seeded outputs identical: {first == second}" if err is None else "second seeded call failed")
    print(f"calls made: {calls}; location: {LOCATIONS[location_index]}; log: {LOG}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
