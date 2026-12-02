"""Unit tests for the closed-book Gemini runner in mnemosyne.generation.closed_book using fakes (no network)."""

import importlib.util
import io
import hashlib
import json
import os
import re
import subprocess
import tempfile
import threading
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import datetime
import enum

import httpx
import httpx2
from google.genai import errors, types
from google.genai._gaos.lib.compat_errors import APIConnectionError, APITimeoutError

from mnemosyne.eval.analysis import analyze
from mnemosyne.eval.golden import read_log

import closed_book_capture as capture
from mnemosyne.generation import closed_book as cb

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "smoke_gemini.py"
spec = importlib.util.spec_from_file_location("smoke_gemini", SCRIPT)
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)


def records(n=1, split="dev"):
    return [{"id": f"q{i}", "question": f"question {i}?", "split": split, "type": 1} for i in range(n)]


def response(text='{"answer": "x", "abstain": false}', prompt=10, candidates=5, thoughts=3, block=None,
             finish="STOP"):
    usage = SimpleNamespace(prompt_token_count=prompt, candidates_token_count=candidates,
                            thoughts_token_count=thoughts, total_token_count=prompt + candidates + thoughts,
                            cached_content_token_count=0)
    return SimpleNamespace(text=text, model_version="m-001", usage_metadata=usage,
                           candidates=[SimpleNamespace(finish_reason=finish)],
                           prompt_feedback=SimpleNamespace(block_reason=block) if block else None)


def client(*outcomes):
    """Fake client returning (or raising) each outcome in turn; records each call's arguments."""
    queue, calls = list(outcomes), []

    def generate_content(**kwargs):
        calls.append(kwargs)
        out = queue.pop(0) if len(queue) > 1 else queue[0]
        if isinstance(out, BaseException):
            raise out
        return out

    return SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)), calls


def api_error(code, status="ERR", message="boom"):
    cls = errors.ServerError if code >= 500 else errors.ClientError
    return cls(code, {"error": {"code": code, "status": status, "message": message}})


class RunTestCase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.log = Path(self.tmp.name) / "log.jsonl"
        self.sleeps = []

    def run_cb(self, fake, recs=None, project=None, **cfg):
        config = cb.Config(**{"max_attempts": 3, "concurrency": 1, "budget_usd": 100.0, **cfg})
        return cb.run(recs or records(), config, fake, self.log, project=project, sleep=self.sleeps.append)

    def completes(self, fake, **kwargs):
        """run_cb's summary; a stop fails the test instead of raising."""
        try:
            return self.run_cb(fake, **kwargs)
        except cb.RunStopped as e:
            self.fail(f"run stopped: {e}")

    def lines(self):
        return [json.loads(x) for x in self.log.read_text().splitlines()] if self.log.exists() else []


class RetryTest(RunTestCase):
    def test_retries_429_then_succeeds(self):
        fake, calls = client(api_error(429, "RESOURCE_EXHAUSTED"), response())
        self.run_cb(fake)
        self.assertEqual([(r["attempt"], r["status"]) for r in self.lines()], [(1, "error"), (2, "ok")])
        self.assertEqual(len(self.sleeps), 1)
        self.assertTrue(0 <= self.sleeps[0] <= cb.BACKOFF_BASE_S)

    def test_retries_5xx_with_exponential_backoff(self):
        fake, calls = client(api_error(503), api_error(500), response())
        self.run_cb(fake)
        self.assertEqual([r["status"] for r in self.lines()], ["error", "error", "ok"])
        self.assertTrue(0 <= self.sleeps[1] <= 2 * cb.BACKOFF_BASE_S)

    def test_no_retry_on_other_4xx(self):
        for code in (400, 403, 404):
            self.log.unlink(missing_ok=True)
            fake, calls = client(api_error(code), response())
            self.run_cb(fake)
            self.assertEqual(len(calls), 1, code)
            self.assertEqual(self.lines()[0]["error_code"], code)

    def test_no_retry_on_blocked_response(self):
        fake, calls = client(response(text=None, block="SAFETY"), response())
        self.run_cb(fake)
        self.assertEqual(len(calls), 1)
        self.assertEqual((self.lines()[0]["status"], self.lines()[0]["block_reason"]), ("blocked", "SAFETY"))

    def test_no_retry_on_a_parsed_but_wrong_answer(self):
        fake, calls = client(response(text='{"answer": "wrong", "abstain": false}'), response())
        self.run_cb(fake)
        self.assertEqual((len(calls), [r["status"] for r in self.lines()]), (1, ["ok"]))

    def test_timeout_is_retried_up_to_max_attempts(self):
        fake, calls = client(TimeoutError("slow"), httpx.ReadTimeout("slow"), TimeoutError("slow"))
        self.completes(fake, max_attempts=3)
        got = self.lines()
        self.assertEqual(len(calls), 3)
        self.assertEqual([r["error_class"] for r in got], ["TimeoutError", "ReadTimeout", "TimeoutError"])

    def test_per_call_timeout_in_request_config(self):
        fake, calls = client(response())
        self.run_cb(fake, timeout_s=7.5)
        self.assertEqual(calls[0]["config"].http_options.timeout, 7500)


class StopRuleTest(RunTestCase):
    def setUp(self):
        super().setUp()
        self.assertTrue(hasattr(cb, "RunStopped"), "closed_book has no RunStopped")

    def test_resolved_429_and_504_are_counted_and_do_not_stop(self):
        fake, calls = client(api_error(429, "RESOURCE_EXHAUSTED"), response(), api_error(504), response(), response())
        summary = self.run_cb(fake, recs=records(3))
        self.assertEqual(len(calls), 5)
        self.assertEqual({k: summary.get(k) for k in ("n429", "n504", "retries")}, {"n429": 1, "n504": 1, "retries": 2})

    def test_exhausted_key_is_recorded_and_the_run_continues(self):
        fake, calls = client(api_error(504), api_error(504), api_error(504), response())
        summary = self.completes(fake, recs=records(5))
        self.assertEqual(len(calls), 7)
        self.assertEqual(summary.get("exhausted_keys"), [["q0", 0]])
        self.assertEqual(sorted(k[3] for k in cb.done_keys(self.log)), ["q1", "q2", "q3", "q4"])

    def test_every_key_not_done_is_counted_failed_with_its_reason(self):
        fake, _ = client(api_error(400), api_error(504), api_error(504), api_error(504), response())
        summary = self.completes(fake, recs=records(4))
        self.assertEqual((summary.get("exhausted_keys"), summary.get("failed_keys"), summary.get("failed_key_list")),
                         ([["q1", 0]], 2, [["q0", 0, "ClientError 400"], ["q1", 0, "exhausted"]]))

    def test_clean_run_has_no_failed_keys(self):
        summary = self.completes(client(response())[0], recs=records(2))
        self.assertEqual((summary.get("failed_keys"), summary.get("failed_key_list")), (0, []))

    def test_failed_key_list_is_capped_at_50_and_the_count_is_exact(self):
        def generate_content(contents, **_):
            if int(contents.rsplit("question ", 1)[1].rstrip("?")) % 2 == 0:
                raise api_error(400)
            return response()

        fake = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
        summary = self.completes(fake, recs=records(102))
        self.assertEqual((summary.get("failed_keys"), len(summary.get("failed_key_list") or [])), (51, 50))
        self.assertEqual(summary["failed_key_list"][-1], ["q98", 0, "ClientError 400"])

    def test_exhausted_key_is_sent_again_on_resume(self):
        fake, _ = client(api_error(504), api_error(504), api_error(504), response())
        self.completes(fake, recs=records(2))
        fake, calls = client(response())
        self.assertEqual(self.completes(fake, recs=records(2)).get("exhausted_keys"), [])
        self.assertEqual([c["contents"].rsplit("Question: ", 1)[1] for c in calls], ["question 0?"])

    def test_fourteen_consecutive_failures_do_not_stop(self):
        fake, calls = client(*[api_error(400)] * 14, response())
        summary = self.completes(fake, recs=records(20))
        self.assertEqual((len(calls), summary.get("stop_rule")), (20, None))

    def test_fifteen_consecutive_failures_stop_and_name_the_rule(self):
        fake, calls = client(*[api_error(400)] * 15, response())
        with self.assertRaises(cb.RunStopped) as stop:
            self.run_cb(fake, recs=records(20))
        self.assertEqual(len(calls), 15)
        self.assertEqual(stop.exception.summary.get("stop_rule"), {"rule": "consecutive_failures", "value": 15})

    def test_an_ok_attempt_resets_the_consecutive_count(self):
        fake, calls = client(*([api_error(400)] * 10 + [response()]) * 2, response())
        self.completes(fake, recs=records(25))
        self.assertEqual(len(calls), 25)

    def test_a_blocked_reply_resets_the_consecutive_count(self):
        fake, calls = client(*([api_error(400)] * 10 + [response(text=None, block="SAFETY")]) * 2, response())
        self.completes(fake, recs=records(25))
        self.assertEqual(len(calls), 25)

    def test_ten_429s_in_forty_attempts_do_not_stop(self):
        fake, calls = client(*[api_error(429, "RESOURCE_EXHAUSTED"), response()] * 10, *[response()] * 20)
        summary = self.completes(fake, recs=records(30))
        self.assertEqual((summary.get("n429"), summary.get("stop_rule")), (10, None))

    def test_eleven_429s_in_forty_attempts_stop_and_name_the_rule(self):
        # The 429s are attempts 1 and 22, 24, ... 40, so the 11th arrives with all 11 in one window of 40.
        tail = [api_error(429, "RESOURCE_EXHAUSTED"), response()] * 10
        fake, calls = client(api_error(429, "RESOURCE_EXHAUSTED"), *[response()] * 20, *tail, response())
        with self.assertRaises(cb.RunStopped) as stop:
            self.run_cb(fake, recs=records(40))
        # The key in flight makes its retry; no new key starts.
        self.assertEqual(len(calls), 41)
        self.assertEqual(stop.exception.summary.get("stop_rule"), {"rule": "429_window", "value": 11})

    def test_429_window_slides(self):
        # One more ok than above makes the 11th 429 attempt 41, when attempt 1 has left the window.
        tail = [api_error(429, "RESOURCE_EXHAUSTED"), response()] * 10
        fake, calls = client(api_error(429, "RESOURCE_EXHAUSTED"), *[response()] * 21, *tail, response())
        summary = self.completes(fake, recs=records(40))
        self.assertEqual((summary.get("n429"), summary.get("stop_rule")), (11, None))

    def test_a_stop_writes_only_the_attempt_lines(self):
        # Fifteen consecutive failures: five keys of three retryable error lines each; no line of its own.
        fake, _ = client(api_error(504))
        with self.assertRaises(cb.RunStopped):
            self.run_cb(fake, recs=records(10))
        self.assertEqual([(r["qid"], r["attempt"], r["retryable"]) for r in self.lines()],
                         [(f"q{i}", a, True) for i in range(5) for a in (1, 2, 3)])
        # Budget: the two billed ok lines and nothing after them.
        self.log.unlink()
        fake, _ = client(response(prompt=1_000_000, candidates=0, thoughts=0))
        with self.assertRaises(cb.BudgetExceeded):
            self.run_cb(fake, recs=records(5), budget_usd=2.0)
        self.assertEqual([(r["qid"], r["status"]) for r in self.lines()], [("q0", "ok"), ("q1", "ok")])

    def test_run_without_budget_raises_before_any_call(self):
        fake, calls = client(response())
        with self.assertRaisesRegex(ValueError, "budget_usd"):
            self.run_cb(fake, budget_usd=None)
        self.assertEqual((calls, self.log.exists()), ([], False))

    def test_budget_stop_is_a_run_stop(self):
        self.assertTrue(issubclass(cb.BudgetExceeded, cb.RunStopped))

    def test_budget_stop_names_the_rule_and_the_spend(self):
        fake, _ = client(response(prompt=1_000_000, candidates=0, thoughts=0))
        with self.assertRaises(cb.BudgetExceeded) as stop:
            self.run_cb(fake, recs=records(5), budget_usd=2.0)
        self.assertEqual(stop.exception.summary.get("stop_rule"), {"rule": "budget", "value": 3.0})

    def test_non_retryable_error_stop_names_the_rule_and_the_error_class(self):
        fake, _ = client(ValueError("bad reply"), response())
        with self.assertRaises(cb.RunStopped) as stop:
            self.run_cb(fake, recs=records(3))
        self.assertEqual(stop.exception.summary.get("stop_rule"), {"rule": "non_retryable_error", "value": "ValueError"})

    def test_exception_escaping_a_worker_stops_with_the_non_retryable_rule(self):
        with (mock.patch.object(cb, "call", side_effect=LookupError("worker state lost")),
              self.assertRaises(cb.RunStopped) as stop):
            self.run_cb(client(response())[0], recs=records(3))
        self.assertEqual(stop.exception.summary.get("stop_rule"), {"rule": "non_retryable_error", "value": "LookupError"})

    def test_after_a_stop_no_new_key_starts_but_a_running_key_finishes_its_retry_chain(self):
        # q0..q13 fail once each without a retry; q14's 504 is the fifteenth failure in a row, then its retry is ok.
        fake, calls = client(*[api_error(400)] * 14, api_error(504), response())
        with self.assertRaises(cb.RunStopped) as stop:
            self.run_cb(fake, recs=records(20))
        self.assertEqual(len(calls), 16)
        self.assertEqual([(r["qid"], r["attempt"], r["status"]) for r in self.lines()],
                         [(f"q{i}", 1, "error") for i in range(15)] + [("q14", 2, "ok")])
        self.assertEqual(stop.exception.summary["submitted"], 15)

    def test_a_non_retryable_stop_is_kept_when_its_billed_reply_passes_the_budget(self):
        usage = response(prompt=3_000_000, candidates=0, thoughts=0).usage_metadata
        fake, _ = client(PostReplyTest.reply(self, usage, []), response())
        with self.assertRaises(cb.RunStopped) as stop:
            self.run_cb(fake, recs=records(3), budget_usd=2.0)
        self.assertEqual(stop.exception.summary.get("stop_rule"), {"rule": "non_retryable_error", "value": "ValueError"})

    def test_a_consecutive_failures_stop_is_kept_when_a_later_cost_passes_the_budget(self):
        def call(client, cfg, key, contents, schema, sample, project, write, sleep):
            for attempt in range(1, 16):
                write({"qid": key, "sample": sample, "attempt": attempt, "status": "error",
                       "retryable": False, "error_code": 400, "error_class": "ClientError", "usage_present": False})
            return 3.0

        with mock.patch.object(cb, "call", call), self.assertRaises(cb.RunStopped) as stop:
            self.run_cb(client(response())[0], recs=records(3), budget_usd=2.0)
        self.assertEqual(stop.exception.summary.get("stop_rule"), {"rule": "consecutive_failures", "value": 15})

    def test_a_budget_stop_is_kept_when_a_running_key_then_fills_the_429_window(self):
        started, released = threading.Event(), threading.Event()

        class Gate(threading.BoundedSemaphore):
            # A worker releases the gate only after its cost is added, so the first release follows q0's billing.
            def release(self, n=1):
                super().release(n)
                released.set()

        # q0 is billed past the cap only once q1 is running; q1 then logs its 429s.
        def call(client, cfg, key, contents, schema, sample, project, write, sleep):
            if key == "q0":
                started.wait(5)
                return 3.0
            started.set()
            self.assertTrue(released.wait(5), "q0 never released the gate")
            for attempt in range(1, 12):
                write({"qid": key, "sample": sample, "attempt": attempt, "status": "error",
                       "retryable": True, "error_code": 429, "error_class": "ClientError", "usage_present": False})
            return 0.0

        with (mock.patch.object(cb, "call", call), mock.patch.object(cb.threading, "BoundedSemaphore", Gate),
              self.assertRaises(cb.BudgetExceeded) as stop):
            self.run_cb(client(response())[0], recs=records(3), budget_usd=2.0, concurrency=2, max_attempts=20)
        self.assertEqual(stop.exception.summary.get("n429"), 11)
        self.assertEqual(stop.exception.summary.get("stop_rule"), {"rule": "budget", "value": 3.0})


class ExhaustedKeyEndToEndTest(RunTestCase):
    def test_two_workers_one_key_always_fails_the_run_completes_and_analysis_counts_it_failed(self):
        def generate_content(contents, **_):
            if contents.endswith("question 1?"):
                raise api_error(504)
            return response()

        fake = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
        recs = [{**r, "template_id": "t1_technique_name", "answer_type": "string", "gold": "x", "expected_behavior": "answer",
                 "enumeration": False} for r in records(4)]
        summary = self.completes(fake, recs=recs, concurrency=2)
        self.assertEqual(summary["exhausted_keys"], [["q1", 0]])
        self.assertEqual(sorted(k[3] for k in cb.done_keys(self.log)), ["q0", "q2", "q3"])
        cfg = cb.Config(max_attempts=3, concurrency=2, budget_usd=100.0)
        m = {"dev_sha256": "a" * 64, "qids": [r["id"] for r in recs], "samples": 1, "prompt_sha256": "p",
             "config": vars(cfg), "git_head": "h", "dirty": False, "dirty_sha256": "d"}
        cell = analyze([("log", read_log(self.log)[0])], {"m-1": m}, recs, "a" * 64)["cells"]["abstain-v1/default/0.0"]
        self.assertEqual((cell["answer"]["n"], cell["answer"]["correct"], cell["answer"]["failed"]), (4, 3, 1))


class ResumeTest(RunTestCase):
    def test_skips_keys_with_an_ok_line_only(self):
        key = {"thinking_level": "default", "temperature": 0.0, "sample": 0}
        self.log.write_text(
            json.dumps({"prompt_id": "abstain-v1", "qid": "q0", "status": "ok", **key}) + "\n"
            + json.dumps({"prompt_id": "abstain-v1", "qid": "q1", "status": "error", **key}) + "\n"
            + json.dumps({"prompt_id": "forced-v1", "qid": "q2", "status": "ok", **key}) + "\n")
        fake, calls = client(response())
        self.run_cb(fake, recs=records(3), prompt_id="abstain-v1")
        self.assertEqual([c["contents"].rsplit("Question: ", 1)[1] for c in calls], ["question 1?", "question 2?"])

    def test_billed_no_candidates_and_safety_replies_are_ok_and_not_resent(self):
        empty = response(text=None)
        empty.candidates = []
        fake, calls = client(empty, response(text='{"answer": "x", "abstain": false}', finish="SAFETY"))
        self.run_cb(fake, recs=records(2))
        self.assertEqual([(x["qid"], x["status"], x["finish_reason"], x["text"]) for x in self.lines()],
                         [("q0", "ok", None, None), ("q1", "ok", "SAFETY", '{"answer": "x", "abstain": false}')])
        self.run_cb(fake, recs=records(2))
        self.assertEqual((len(calls), len(self.lines())), (2, 2))

    def test_partial_final_line_is_moved_aside_and_its_key_resent(self):
        key = {"prompt_id": "abstain-v1", "thinking_level": "default", "temperature": 0.0, "sample": 0}
        fragment = '{"prompt_id": "abstain-v1", "qid": "q1", "st'
        self.log.write_text(json.dumps({**key, "qid": "q0", "status": "ok"}) + "\n" + fragment)
        fake, calls = client(response())
        err = io.StringIO()
        try:
            with redirect_stderr(err):
                self.run_cb(fake, recs=records(2))
        except Exception as e:
            self.fail(f"resume over a partial final line raised {e!r}")
        self.assertEqual([c["contents"].rsplit("Question: ", 1)[1] for c in calls], ["question 1?"])
        self.assertEqual([(x["qid"], x["status"]) for x in self.lines()], [("q0", "ok"), ("q1", "ok")])
        (sidecar,) = self.log.parent.glob(f"{self.log.name}.partial-line2-*")
        self.assertEqual(sidecar.read_text(), fragment)
        self.assertEqual(err.getvalue().count("\n"), 1)
        self.assertIn(sidecar.name, err.getvalue())

    def test_thinking_setting_is_part_of_the_key(self):
        fake, calls = client(response())
        self.run_cb(fake, recs=records(2), thinking_level="LOW")
        self.run_cb(fake, recs=records(2), thinking_level="default")
        self.assertEqual(len(calls), 4)
        self.run_cb(fake, recs=records(2), thinking_level="LOW")
        self.assertEqual(len(calls), 4)

    def test_blocked_key_is_done(self):
        key = {"prompt_id": "abstain-v1", "thinking_level": "default", "temperature": 0.0, "sample": 0}
        self.log.write_text(json.dumps({**key, "qid": "q0", "status": "blocked", "block_reason": "SAFETY"}) + "\n")
        fake, calls = client(response())
        self.run_cb(fake, recs=records(2))
        self.assertEqual([c["contents"].rsplit("Question: ", 1)[1] for c in calls], ["question 1?"])

    def test_complete_last_line_without_newline_gets_one_and_new_records_start_on_their_own_line(self):
        key = {"prompt_id": "abstain-v1", "thinking_level": "default", "temperature": 0.0, "sample": 0}
        first = json.dumps({**key, "qid": "q0", "status": "ok"})
        self.log.write_text(first)
        fake, calls = client(response())
        err = io.StringIO()
        with redirect_stderr(err):
            self.run_cb(fake, recs=records(2))
        try:
            got = self.lines()
        except json.JSONDecodeError as e:
            self.fail(f"log not parseable after resume: {e!r}")
        self.assertEqual([(x["qid"], x["status"]) for x in got], [("q0", "ok"), ("q1", "ok")])
        self.assertTrue(self.log.read_text().startswith(first + "\n"))
        self.assertEqual(err.getvalue().count("\n"), 1)
        self.assertEqual(list(self.log.parent.glob("*.partial-*")), [])

    def test_two_repairs_in_the_same_second_get_distinct_sidecars(self):
        fixed = datetime.datetime(2026, 10, 27, 12, 0, 0, tzinfo=datetime.UTC)
        clock = SimpleNamespace(UTC=datetime.UTC, datetime=SimpleNamespace(now=lambda tz=None: fixed))
        fragments = ['{"qid": "q1", "st', '{"qid": "q1", "sta']
        real_open, opens = Path.open, []

        # A sidecar name that never changes would retry forever; the bound turns that into a failure here.
        def bounded_open(path, mode="r", *args, **kwargs):
            if mode == "xb":
                opens.append(path)
                if len(opens) > 10:
                    raise AssertionError(f"{len(opens)} sidecar opens, last {path.name}")
            return real_open(path, mode, *args, **kwargs)

        with (mock.patch.object(cb, "datetime", clock), mock.patch.object(Path, "open", bounded_open),
              redirect_stderr(io.StringIO())):
            for fragment in fragments:
                self.log.write_text('{"qid": "q0"}\n' + fragment)
                try:
                    cb.move_partial_line(self.log)
                except Exception as e:
                    self.fail(f"second repair in the same second raised {e!r}")
        sidecars = sorted(self.log.parent.glob(f"{self.log.name}.partial-line2-*"))
        self.assertEqual(sorted(x.read_text() for x in sidecars), sorted(fragments))

    def test_sample_is_part_of_the_key(self):
        fake, calls = client(response())
        config = cb.Config(max_attempts=3, concurrency=1, budget_usd=100.0)
        cb.run(records(1), config, fake, self.log, samples=2, sleep=self.sleeps.append)
        cb.run(records(1), config, fake, self.log, samples=3, sleep=self.sleeps.append)
        self.assertEqual([x["sample"] for x in self.lines()], [0, 1, 2])
        self.assertEqual(len(calls), 3)

    def test_temperature_is_part_of_the_key(self):
        fake, calls = client(response())
        self.run_cb(fake, temperature=0.0)
        self.run_cb(fake, temperature=1.0)
        self.assertEqual(len(calls), 2)


class BudgetTest(RunTestCase):
    def test_aborts_once_spend_exceeds_cap(self):
        # Each call: 1M input tokens at 1.50 USD per million, so the second call takes spend past the cap.
        fake, calls = client(response(prompt=1_000_000, candidates=0, thoughts=0))
        with self.assertRaises(cb.BudgetExceeded):
            self.run_cb(fake, recs=records(5), budget_usd=2.0)
        self.assertEqual(len(calls), 2)

    def test_cost_counts_thinking_as_output(self):
        usage = SimpleNamespace(prompt_token_count=1_000_000, candidates_token_count=1_000_000,
                                thoughts_token_count=1_000_000)
        self.assertAlmostEqual(cb.cost_usd(usage), 1.50 + 2 * 7.50)


class ConcurrencyTest(RunTestCase):
    def test_exactly_concurrency_calls_in_flight(self):
        # The barrier holds calls inside the fake until four are present, so a lower bound times out; the pause
        # after it gives a fifth call time to enter if the bound is higher.
        active, peak, lock = [0], [0], threading.Lock()
        barrier = threading.Barrier(4, timeout=5)

        def held(**_):
            with lock:
                active[0] += 1
                peak[0] = max(peak[0], active[0])
            barrier.wait()
            time.sleep(0.05)
            with lock:
                active[0] -= 1
            return response()

        fake = SimpleNamespace(models=SimpleNamespace(generate_content=held))
        self.run_cb(fake, recs=records(24), concurrency=4)
        self.assertEqual(len(self.lines()), 24)
        self.assertEqual(peak[0], 4)


class TimeoutClassTest(RunTestCase):
    REQUEST = httpx.Request("POST", "https://example.invalid/")
    CLASSES = [TimeoutError, httpx.ConnectTimeout, httpx.ReadTimeout, httpx.WriteTimeout, httpx.PoolTimeout,
               httpx2.ConnectTimeout, httpx2.ReadTimeout, httpx2.WriteTimeout, httpx2.PoolTimeout, APITimeoutError]

    def make(self, cls):
        return cls(request=self.REQUEST) if cls is APITimeoutError else cls("timed out")

    def test_each_timeout_class_is_retried(self):
        for cls in self.CLASSES:
            with self.subTest(cls=f"{cls.__module__}.{cls.__name__}"):
                self.log.unlink(missing_ok=True)
                fake, calls = client(self.make(cls), response())
                try:
                    self.run_cb(fake)
                except Exception as e:
                    self.fail(f"{cls.__name__} not handled as a timeout: {e!r}")
                self.assertEqual([(r["error_class"], r["status"]) for r in self.lines()],
                                 [(cls.__name__, "error"), (None, "ok")])


class TransportErrorTest(RunTestCase):
    REQUEST = httpx.Request("POST", "https://example.invalid/")
    CLASSES = [httpx.ConnectError, httpx.ReadError, httpx.WriteError, httpx.RemoteProtocolError,
               httpx2.ConnectError, httpx2.ReadError, httpx2.WriteError, httpx2.RemoteProtocolError, APIConnectionError]

    def test_each_transport_error_is_retried(self):
        for cls in self.CLASSES:
            with self.subTest(cls=f"{cls.__module__}.{cls.__name__}"):
                self.log.unlink(missing_ok=True)
                error = cls(request=self.REQUEST) if cls is APIConnectionError else cls("connection lost")
                fake, calls = client(error, response())
                try:
                    self.run_cb(fake)
                except Exception as e:
                    self.fail(f"{cls.__name__} not retried: {e!r}")
                self.assertEqual([(r["error_class"], r["status"], r.get("retryable")) for r in self.lines()],
                                 [(cls.__name__, "error", True), (None, "ok", None)])

    def test_unexpected_exception_is_logged_and_stops_the_run(self):
        fake, calls = client(RuntimeError("bad state for someone@host.-invalid"), response())
        try:
            self.run_cb(fake, recs=records(3))
            got = None
        except cb.RunStopped as e:
            got = e
        except Exception as e:
            self.fail(f"unexpected exception escaped the run: {e!r}")
        self.assertIsInstance(got, cb.RunStopped)
        self.assertIn("RuntimeError", str(got))
        self.assertEqual(len(calls), 1)
        (line,) = self.lines()
        self.assertEqual((line["status"], line["retryable"], line["error_class"], line["error_code"]),
                         ("error", False, "RuntimeError", None))
        self.assertNotIn("someone@host.-invalid", line["error"])
        self.assertIn("<email>", line["error"])


class PostReplyTest(RunTestCase):
    """A reply that raises once returned is billed, logged once as an error, not re-sent, and stops the run."""

    FIELDS = ("status", "attempt", "retryable", "error_class", "error_code", "prompt_tokens", "candidate_tokens",
              "thought_tokens", "total_tokens", "cached_tokens", "cost_usd", "cost_read", "usage_present")

    def reply(self, usage, candidates):
        class Reply(SimpleNamespace):
            @property
            def text(self):
                raise ValueError("no text part; ask someone@host.-invalid")

        return Reply(model_version="m-001", usage_metadata=usage, candidates=candidates, prompt_feedback=None)

    def stopped(self, fake):
        try:
            self.run_cb(fake, recs=records(3))
        except cb.RunStopped as e:
            return e
        except Exception as e:
            self.fail(f"post-reply exception escaped the run: {e!r}")
        self.fail("run did not stop")

    def check(self, fake, calls, error_class, tokens=(10, 5, 3, 18, 0), cost=75e-6, cost_read=True, usage=True):
        stop = self.stopped(fake)
        self.assertIn(f"q0 failed with {error_class}", str(stop))
        self.assertEqual(len(calls), 1)
        self.assertEqual(stop.summary["cost_usd"], round(cost, 6))
        (line,) = self.lines()
        self.assertEqual(tuple(line.get(k) for k in self.FIELDS),
                         ("error", 1, False, error_class, None, *tokens, cost, cost_read, usage))
        self.assertNotIn("someone@host.-invalid", line["error"])
        self.assertEqual(cb.done_keys(self.log), set())

    def test_text_raising_is_billed_logged_once_not_retried_and_stops_the_run(self):
        usage = response().usage_metadata
        fake, calls = client(self.reply(usage, [SimpleNamespace(finish_reason="STOP")]), response())
        self.check(fake, calls, "ValueError")

    def test_no_usage_and_text_raising(self):
        fake, calls = client(self.reply(None, [SimpleNamespace(finish_reason="STOP")]), response())
        self.check(fake, calls, "ValueError", tokens=(None,) * 5, cost=0.0, usage=False)

    def test_no_candidates_and_text_raising(self):
        usage = response().usage_metadata
        fake, calls = client(self.reply(usage, []), response())
        self.check(fake, calls, "ValueError")

    def test_unreadable_usage_costs_zero_and_is_flagged_and_the_readable_counts_are_logged(self):
        class Usage(SimpleNamespace):
            @property
            def thoughts_token_count(self):
                raise RuntimeError("usage unreadable for someone@host.-invalid")

        usage = Usage(prompt_token_count=10, candidates_token_count=5, total_token_count=18,
                      cached_content_token_count=0)
        reply = response()
        reply.usage_metadata = usage
        fake, calls = client(reply, response())
        self.check(fake, calls, "RuntimeError", tokens=(10, 5, None, 18, 0), cost=0.0, cost_read=False)


class EnumLogTest(RunTestCase):
    def test_finish_and_block_reasons_logged_as_names(self):
        class Plain(enum.Enum):
            DONE = 1

        cases = [(types.FinishReason.MAX_TOKENS, None, "MAX_TOKENS", None, "ok"),
                 (Plain.DONE, None, "DONE", None, "ok"),
                 (None, types.BlockedReason.PROHIBITED_CONTENT, None, "PROHIBITED_CONTENT", "blocked")]
        for finish, block, want_finish, want_block, status in cases:
            with self.subTest(finish=finish, block=block):
                self.log.unlink(missing_ok=True)
                fake, calls = client(response(finish=finish, block=block))
                try:
                    self.run_cb(fake)
                except Exception as e:
                    self.fail(f"log line not serialisable: {e!r}")
                (line,) = self.lines()
                self.assertEqual((line["finish_reason"], line["block_reason"], line["status"]),
                                 (want_finish, want_block, status))
                self.assertEqual(json.loads(json.dumps(line)), line)


class ThinkingTest(RunTestCase):
    def test_default_sets_no_thinking_config_and_is_logged(self):
        self.assertEqual(cb.Config().thinking_level, "default")
        fake, calls = client(api_error(503), response())
        self.run_cb(fake, thinking_level="default")
        self.assertIsNone(calls[0]["config"].thinking_config)
        self.assertEqual([r["thinking_level"] for r in self.lines()], ["default", "default"])

    def test_level_sets_thinking_config(self):
        fake, calls = client(response())
        self.run_cb(fake, thinking_level="HIGH")
        self.assertEqual(calls[0]["config"].thinking_config.thinking_level, types.ThinkingLevel.HIGH)


class SubsetTest(unittest.TestCase):
    DEV = Path(__file__).resolve().parents[1] / "data" / "golden" / "dev.jsonl"

    def setUp(self):
        if not self.DEV.exists():
            self.skipTest("data/golden/dev.jsonl is absent")
        self.rows = cb.read_jsonl(self.DEV)

    def ids(self, n, seed):
        return [r["id"] for r in cb.select_subset(self.rows, n, seed)]

    def test_n_per_type(self):
        picked = cb.select_subset(self.rows, 5, 1)
        types_ = {r["type"] for r in self.rows}
        self.assertEqual({t: sum(r["type"] == t for r in picked) for t in types_}, dict.fromkeys(types_, 5))

    def test_same_n_and_seed_give_same_ids(self):
        first = self.ids(5, 1)
        self.rows = cb.read_jsonl(self.DEV)
        self.assertEqual(self.ids(5, 1), first)

    def test_input_order_does_not_matter(self):
        self.assertEqual(set(self.ids(5, 1)), {r["id"] for r in cb.select_subset(self.rows[::-1], 5, 1)})

    def test_different_seed_gives_different_set(self):
        self.assertNotEqual(set(self.ids(5, 1)), set(self.ids(5, 2)))

    def test_dev_rows_only(self):
        rows = self.rows + [{**self.rows[0], "id": "qtest", "split": "test"}]
        with self.assertRaisesRegex(ValueError, "dev"):
            cb.select_subset(rows, 5, 1)

    def test_too_few_rows_raises(self):
        with self.assertRaisesRegex(ValueError, "type"):
            cb.select_subset(self.rows, 10_000, 1)


class GuardTest(RunTestCase):
    def test_non_dev_record_raises_before_any_call(self):
        fake, calls = client(response())
        with self.assertRaisesRegex(ValueError, "dev"):
            self.run_cb(fake, recs=records(2) + records(1, split="test"))
        self.assertEqual(calls, [])
        with self.assertRaisesRegex(ValueError, "dev"):
            cb.plan([{"id": "q", "question": "?"}], cb.Config(), 1, set())


class NonDevRunTest(RunTestCase):
    def test_one_non_dev_record_makes_no_call_and_writes_no_log(self):
        fake, calls = client(response())
        with self.assertRaisesRegex(ValueError, "dev"):
            self.run_cb(fake, recs=records(1, split="test"))
        self.assertEqual((calls, self.log.exists()), ([], False))


class LogTest(RunTestCase):
    FIELDS = {"prompt_id", "qid", "sample", "attempt", "seed", "temperature", "thinking_level", "model",
              "model_version", "location", "finish_reason", "block_reason", "prompt_tokens", "candidate_tokens",
              "thought_tokens", "total_tokens", "cached_tokens", "latency_s", "error_class", "text", "status"}

    def test_fields_of_an_ok_line(self):
        fake, calls = client(response())
        self.run_cb(fake, prompt_id="forced-v1", seed=7, thinking_level="LOW", temperature=0.0)
        (line,) = self.lines()
        self.assertLessEqual(self.FIELDS, set(line))
        self.assertEqual({k: line[k] for k in ("prompt_id", "qid", "sample", "attempt", "seed", "thinking_level",
                                               "model_version", "finish_reason", "prompt_tokens",
                                               "candidate_tokens", "thought_tokens", "total_tokens", "status")},
                         {"prompt_id": "forced-v1", "qid": "q0", "sample": 0, "attempt": 1, "seed": 7,
                          "thinking_level": "LOW", "model_version": "m-001", "finish_reason": "STOP",
                          "prompt_tokens": 10, "candidate_tokens": 5, "thought_tokens": 3, "total_tokens": 18,
                          "status": "ok"})
        config = calls[0]["config"]
        self.assertEqual((config.seed, config.thinking_config.thinking_level.value), (7, "LOW"))

    def test_each_line_is_on_disk_before_the_next_call(self):
        seen = []

        def generate_content(**_):
            seen.append(len(self.log.read_text().splitlines()) if self.log.exists() else 0)
            return response()

        self.run_cb(SimpleNamespace(models=SimpleNamespace(generate_content=generate_content)), recs=records(3))
        self.assertEqual(seen, [0, 1, 2])

    def test_error_text_is_redacted(self):
        secret = ("denied for projects/fake-proj-123/locations/global user someone@host.-invalid "
                  "token ya29.FAKEtoken-abc in fake-proj-123")
        fake, calls = client(api_error(403, "PERMISSION_DENIED", secret))
        self.run_cb(fake, project="fake-proj-123")
        text = self.log.read_text()
        for leaked in ("fake-proj-123", "someone@host.-invalid", "ya29.FAKEtoken"):
            self.assertNotIn(leaked, text)
        self.assertEqual(cb.redact(secret, "fake-proj-123"), smoke.redact(secret, "fake-proj-123"))


class PromptTest(unittest.TestCase):
    def test_smoke_v0_is_the_smoke_prompt_and_schema(self):
        self.assertEqual(cb.PROMPTS["smoke-v0"], (smoke.PROMPT, smoke.SCHEMA))

    def test_v1_prompts_and_schemas(self):
        abstain, abstain_schema = cb.PROMPTS["abstain-v1"]
        forced, forced_schema = cb.PROMPTS["forced-v1"]
        self.assertTrue(abstain.startswith("You are answering from memory only; no documents are provided. Give "))
        self.assertTrue(forced.endswith("Reply only with JSON matching the schema.\n\nQuestion: {question}"))
        self.assertEqual(abstain_schema["required"], ["answer", "abstain"])
        self.assertEqual((forced_schema["required"], set(forced_schema["properties"])), (["answer"], {"answer"}))


class DryRunTest(unittest.TestCase):
    def main(self, *args, recs=None):
        """Run main with the client and auth patched to fail if used; return (exit code, stdout, mocks)."""
        with tempfile.TemporaryDirectory() as tmp:
            dev, self.log = Path(tmp) / "dev.jsonl", Path(tmp) / "log.jsonl"
            dev.write_text("".join(json.dumps(r) + "\n" for r in recs or records(3)))
            out = io.StringIO()
            with (mock.patch.object(cb.genai, "Client", side_effect=AssertionError("client built")) as c,
                  mock.patch.object(cb.google.auth, "default", side_effect=AssertionError("auth used")) as a,
                  redirect_stdout(out)):
                try:
                    code = cb.main(["--dev", str(dev), "--log", str(self.log), *args])
                except SystemExit as e:
                    code = e.code
            self.assertFalse(c.called or a.called, "client or credentials used")
            return code, out.getvalue()

    def test_dry_run_builds_no_client_and_prints_plan(self):
        code, out = self.main("--dry-run", "--samples", "2")
        self.assertEqual((code, self.log.exists()), (0, False))
        self.assertIn("planned calls: 6", out)

    def test_dry_run_explains_estimate(self):
        code, out = self.main("--dry-run", "--samples", "2", "--budget-usd", "5")
        chars = len(cb.PROMPTS["abstain-v1"][0].format(question="question 0?"))
        in_tok, out_tok = max(chars / 4, 210.5), cb.ASSUMED_OUTPUT_TOKENS
        self.assertEqual((getattr(cb, "MIN_INPUT_TOKENS", None), out_tok), (210.5, 700))
        self.assertGreater(in_tok, chars / 4)
        self.assertIn(f"assumed input tokens per call: {in_tok:.1f} (max of characters / 4 and 210.5)", out)
        self.assertIn(f"assumed output tokens per call, thinking included: {out_tok}", out)
        self.assertIn("prices USD per million tokens: input 1.5, output 7.5", out)
        self.assertIn(f"estimated cost USD: {6 * (in_tok * 1.50 + out_tok * 7.50) / 1e6:.4f} (cap 5.0)", out)
        self.assertIn(f"ceiling cost USD: {6 * (in_tok * 1.50 + 8192 * 7.50) / 1e6:.4f} "
                      "(output at max_output_tokens 8192)", out)

    def test_default_max_output_tokens(self):
        self.assertEqual(cb.Config().max_output_tokens, 8192)

    def test_default_timeout_and_attempts(self):
        self.assertEqual((cb.Config().timeout_s, cb.Config().max_attempts), (150.0, 4))

    def test_cli_defaults_timeout_and_attempts(self):
        code, out = self.main("--dry-run")
        config = json.loads(next(x for x in out.splitlines() if x.startswith("config: "))[len("config: "):])
        self.assertEqual((config["timeout_s"], config["max_attempts"]), (150.0, 4))

    def test_help_states_timeout_and_attempt_defaults(self):
        code, out = self.main("--help")
        help_text = " ".join(out.split())
        self.assertIn("--timeout-s TIMEOUT_S per-call timeout in seconds (default 150.0)", help_text)
        self.assertIn("--max-attempts MAX_ATTEMPTS attempts per key before it is left for a resume (default 4)",
                      help_text)

    def test_help_documents_exit_codes(self):
        code, out = self.main("--help")
        self.assertIn("exit status: 0 the run completed with every key done and no stop; 1 the run stopped (a stop "
                      "rule or the budget cap), even with keys not done, or the run could not start (a config error, "
                      "a non-dev record, no --budget-usd or no project); 2 a command-line usage error; 3 the run "
                      "completed with one or more keys not done and no stop", " ".join(out.split()))

    def test_dry_run_ceiling_uses_configured_max_output_tokens(self):
        in_tok = max(len(cb.PROMPTS["abstain-v1"][0].format(question="question 0?")) / 4, 210.5)
        price = cb.PRICES_USD_PER_M
        for args, max_out in (((), 8192), (("--max-output-tokens", "1000"), 1000)):
            with self.subTest(max_out=max_out):
                code, out = self.main("--dry-run", *args)
                self.assertIn(f"ceiling cost USD: {3 * (in_tok * price['input'] + max_out * price['output']) / 1e6:.4f} "
                              f"(output at max_output_tokens {max_out})", out)

    def test_dry_run_input_estimate_uses_characters_when_larger(self):
        recs = [{**r, "question": "x" * 4000} for r in records(1)]
        code, out = self.main("--dry-run", recs=recs)
        chars = len(cb.PROMPTS["abstain-v1"][0].format(question="x" * 4000))
        self.assertIn(f"assumed input tokens per call: {chars / 4:.1f} (max of characters / 4 and 210.5)", out)

    def test_dry_run_prints_selected_count_per_type(self):
        recs = [{**r, "type": t} for t in (1, 2, 7) for r in records(4)]
        recs = [{**r, "id": f"{r['id']}-{r['type']}"} for r in recs]
        code, out = self.main("--dry-run", "--limit-per-type", "2", "--seed", "3", recs=recs)
        self.assertIn("selected per type: 1=2 2=2 7=2", out)
        self.assertIn("planned calls: 6", out)

    def test_dry_run_prints_in_flight_overshoot_bound(self):
        in_tok = max(len(cb.PROMPTS["abstain-v1"][0].format(question="question 0?")) / 4, 210.5)
        per_call = (in_tok * cb.PRICES_USD_PER_M["input"] + 8192 * cb.PRICES_USD_PER_M["output"]) / 1e6
        code, out = self.main("--dry-run", "--concurrency", "3")
        self.assertIn(f"cap overshoot bound USD: 3 x {per_call:.4f} = {3 * per_call:.4f} "
                      "(calls in flight when the cap is passed, output at max_output_tokens)", out)

    def test_corrupt_line_before_the_last_stops_the_run_naming_file_and_line(self):
        with tempfile.TemporaryDirectory() as tmp:
            dev, log = Path(tmp) / "dev.jsonl", Path(tmp) / "log.jsonl"
            dev.write_text("".join(json.dumps(r) + "\n" for r in records(2)))
            body = '{"qid": "q0", "st\n' + json.dumps({"qid": "q1", "status": "ok"}) + "\n"
            log.write_text(body)
            err = io.StringIO()
            with (mock.patch.object(cb.genai, "Client", side_effect=AssertionError("client built")) as c,
                  mock.patch.object(cb.google.auth, "default", return_value=(SimpleNamespace(), "p")),
                  redirect_stderr(err)):
                try:
                    got = cb.main(["--dev", str(dev), "--log", str(log), "--budget-usd", "1"])
                except Exception as e:
                    self.fail(f"corrupt log line raised {e!r} instead of exiting")
            self.assertEqual(got, 1)
            self.assertIn(f"{log} line 1", err.getvalue())
            self.assertFalse(c.called)
            self.assertEqual(log.read_text(), body)
            self.assertEqual(sorted(p.name for p in Path(tmp).iterdir()), ["dev.jsonl", "log.jsonl"])

    def test_real_run_without_budget_exits_1_before_client(self):
        err = io.StringIO()
        with redirect_stderr(err):
            code, out = self.main()
        self.assertEqual((code, err.getvalue()), (1, "closed_book: --budget-usd is required for a real run\n"))

    def qids_file(self, *ids):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name) / "qids.txt"
        path.write_text("".join(f"{q}\n" for q in ids))
        return str(path)

    def test_qids_file_runs_exactly_the_listed_ids(self):
        code, out = self.main("--dry-run", "--qids-file", self.qids_file("q2", "", "q0"))
        self.assertEqual(code, 0)
        self.assertEqual([x.split("\t")[1] for x in out.splitlines() if x.startswith("abstain-v1\t")], ["q0", "q2"])
        self.assertIn("planned calls: 2", out)

    def test_qids_file_rejects_unknown_ids(self):
        err = io.StringIO()
        with redirect_stderr(err):
            code, out = self.main("--dry-run", "--qids-file", self.qids_file("q0", "q404"))
        self.assertNotIn(code, (0, None))
        self.assertIn("unknown dev qids: q404", err.getvalue())

    def test_qids_file_rejects_non_dev_rows(self):
        recs = records(2) + [{**records(1, split="test")[0], "id": "qt"}]
        err = io.StringIO()
        with redirect_stderr(err):
            code, out = self.main("--dry-run", "--qids-file", self.qids_file("qt"), recs=recs)
        self.assertEqual(code, 1)
        self.assertIn("closed_book: closed-book runs take dev-split records only", err.getvalue())

    def test_qids_file_and_limit_per_type_are_exclusive(self):
        err = io.StringIO()
        with redirect_stderr(err):
            code, out = self.main("--dry-run", "--qids-file", self.qids_file("q0"), "--limit-per-type", "1")
        self.assertNotIn(code, (0, None))
        self.assertIn("not allowed with argument", err.getvalue())

    def test_concurrency_above_ceiling_is_refused(self):
        self.assertEqual(self.main("--dry-run", "--concurrency", "8")[0], 0)
        code, out = self.main("--dry-run", "--concurrency", "9")
        self.assertNotIn(code, (0, None))


class ManifestTest(unittest.TestCase):
    """A real run in a throwaway git repository, with a fake client, writes a manifest beside its log."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.repo, self.log = Path(tmp.name) / "repo", Path(tmp.name) / "out" / "log.jsonl"
        (self.repo / "src").mkdir(parents=True)
        self.dev = self.repo / "dev.jsonl"
        self.recs = [{**r, "type": t, "id": f"{r['id']}-{t}"} for t in (1, 7) for r in records(2)]
        self.dev.write_text("".join(json.dumps(r) + "\n" for r in self.recs))
        self.extra = []
        (self.repo / "src" / "m.py").write_text("x = 1\n")
        self.git("init", "-q")
        self.git("add", ".")
        self.git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init")
        cwd = os.getcwd()
        os.chdir(self.repo)
        self.addCleanup(os.chdir, cwd)

    def git(self, *args):
        return subprocess.run(["git", *args], cwd=self.repo, check=True, capture_output=True, text=True).stdout

    def real(self, fake):
        """Run main for real with the fake client; return stdout."""
        creds, out = SimpleNamespace(quota_project_id=None), io.StringIO()
        with (mock.patch.object(cb.genai, "Client", return_value=fake),
              mock.patch.object(cb.google.auth, "default", return_value=(creds, "fake-proj")),
              mock.patch.dict(os.environ, {"GOOGLE_CLOUD_PROJECT": ""}), redirect_stdout(out)):
            self.assertEqual(cb.main(["--dev", str(self.dev), "--log", str(self.log), "--budget-usd", "1",
                                      "--thinking-level", "LOW", "--model-seed", "5", *self.extra]), 0)
        return out.getvalue()

    def manifests(self):
        return sorted(self.log.parent.glob("log.manifest-*.json"))

    def manifest(self):
        before = self.manifests()
        self.real(client(response())[0])
        new = [p for p in self.manifests() if p not in before]
        self.assertEqual(len(new), 1, "expected exactly one new manifest beside the log")
        return json.loads(new[0].read_text())

    def test_each_run_writes_the_next_indexed_manifest(self):
        self.manifest()
        first = self.log.parent / "log.manifest-1.json"
        self.assertTrue(first.exists(), "no log.manifest-1.json")
        text = first.read_text()
        self.manifest()
        self.assertEqual([p.name for p in self.manifests()], ["log.manifest-1.json", "log.manifest-2.json"])
        self.assertEqual(first.read_text(), text)

    def test_two_runs_write_the_captured_manifests(self):
        self.manifest()
        self.manifest()
        found = {}
        for path in self.manifests():
            text = path.read_text(encoding="utf-8")
            self.assertEqual(text, json.dumps(json.loads(text), indent=2) + "\n")
            found[path.name] = {k: f"<{k}>" if k in ("git_head", "dirty_sha256") else v
                                for k, v in json.loads(text).items()}
        self.assertEqual(found, capture.MANIFESTS)

    def test_failed_attempts_without_usage_are_not_billed(self):
        ok = response(prompt=1000, candidates=100, thoughts=100)
        fake, calls = client(api_error(504), ok)
        self.recs = self.recs[:1]
        self.dev.write_text(json.dumps(self.recs[0]) + "\n")
        out = self.real(fake)
        lines = [json.loads(x) for x in self.log.read_text().splitlines()]
        self.assertEqual([(x["status"], x.get("usage_present")) for x in lines], [("error", False), ("ok", True)])
        self.assertIn("attempts without usage: 1", out.splitlines())
        summary = json.loads(next(x for x in out.splitlines() if x.startswith("{")))
        self.assertEqual(summary["cost_usd"], round(cb.cost_usd(ok.usage_metadata), 6))

    def test_exception_escaping_a_worker_stops_the_run_with_its_summary_and_no_traceback(self):
        q0, q1 = self.recs[0]["id"], self.recs[1]["id"]
        started, raised, real_call = threading.Event(), threading.Event(), cb.call

        # q0 raises while q1 is in flight; q1 finishes only after that, so its line shows in-flight work completes.
        def call(client, cfg, key, *args):
            if key == q0:
                try:
                    started.wait(5)
                    raise LookupError("worker state lost")
                finally:
                    raised.set()
            started.set()
            raised.wait(5)
            return real_call(client, cfg, key, *args)

        creds, out, err = SimpleNamespace(quota_project_id=None), io.StringIO(), io.StringIO()
        with (mock.patch.object(cb, "call", call), mock.patch.object(cb.genai, "Client", return_value=client(response())[0]),
              mock.patch.object(cb.google.auth, "default", return_value=(creds, "fake-proj")),
              mock.patch.dict(os.environ, {"GOOGLE_CLOUD_PROJECT": ""}), redirect_stdout(out), redirect_stderr(err)):
            try:
                code = cb.main(["--dev", str(self.dev), "--log", str(self.log), "--budget-usd", "1", "--concurrency", "2"])
            except Exception as e:
                self.fail(f"worker exception escaped main: {e!r}")
        self.assertEqual(code, 1, "run did not stop")
        self.assertIn(f"{q0} raised LookupError", err.getvalue())
        summary = json.loads(next(x for x in out.getvalue().splitlines() if x.startswith("{")))
        self.assertEqual((summary["submitted"], summary["attempts"]), (2, 1))
        lines = [json.loads(x) for x in self.log.read_text().splitlines()]
        self.assertEqual([(x["qid"], x["status"]) for x in lines], [(q1, "ok")])
        self.assertNotIn("Traceback", err.getvalue())

    def test_fields(self):
        m = self.manifest()
        text, schema = cb.PROMPTS["abstain-v1"]
        self.assertEqual(m["dev_sha256"], hashlib.sha256(self.dev.read_bytes()).hexdigest())
        self.assertEqual(m["qids"], [r["id"] for r in self.recs])
        self.assertEqual(m["per_type"], {"1": 2, "7": 2})
        self.assertEqual(m["prompt_id"], "abstain-v1")
        self.assertEqual(m["prompt_sha256"],
                         hashlib.sha256(json.dumps([text, schema], sort_keys=True).encode()).hexdigest())
        self.assertEqual(m["config"], {**vars(cb.Config()), "thinking_level": "LOW", "seed": 5, "budget_usd": 1.0})
        self.assertEqual(m["model"], cb.Config().model)
        self.assertEqual(m["git_head"], self.git("rev-parse", "HEAD").strip())
        self.assertIs(m["dirty"], False)
        self.assertEqual(len(m["dirty_sha256"]), 64)

    def test_records_samples_and_seeds(self):
        self.extra = ["--samples", "3"]
        m = self.manifest()
        # --model-seed 5, and sample s is sent with seed + s.
        self.assertEqual((m.get("samples"), m.get("seeds")), (3, [5, 6, 7]))

    def test_dirty_when_a_tracked_file_is_modified(self):
        clean = self.manifest()
        (self.repo / "src" / "m.py").write_text("x = 2\n")
        dirty = self.manifest()
        self.assertIs(dirty["dirty"], True)
        self.assertNotEqual(dirty["dirty_sha256"], clean["dirty_sha256"])

    def test_untracked_source_changes_the_dirty_hash(self):
        clean = self.manifest()
        (self.repo / "src" / "new.py").write_text("y = 1\n")
        dirty = self.manifest()
        self.assertIs(dirty["dirty"], True)
        self.assertNotEqual(dirty["dirty_sha256"], clean["dirty_sha256"])

    def outcome(self, fake, *extra):
        """Run main for real with the fake client, one call at a time; return (exit status, [last stderr line])."""
        creds, err = SimpleNamespace(quota_project_id=None), io.StringIO()
        with (mock.patch.object(cb.genai, "Client", return_value=fake),
              mock.patch.object(cb.google.auth, "default", return_value=(creds, "fake-proj")),
              mock.patch.dict(os.environ, {"GOOGLE_CLOUD_PROJECT": ""}), redirect_stdout(io.StringIO()),
              redirect_stderr(err)):
            code = cb.main(["--dev", str(self.dev), "--log", str(self.log), "--budget-usd", "1",
                            "--concurrency", "1", *extra])
        return code, err.getvalue().splitlines()[-1:]

    def test_completed_run_exits_0_with_a_summary_line(self):
        self.assertEqual(self.outcome(client(response())[0]),
                         (0, ["closed_book: summary exit=0 planned=4 done=4 exhausted=0 failed=0 stop=none"]))

    def test_completed_run_with_exhausted_keys_exits_3(self):
        fake, _ = client(api_error(504), response())
        self.assertEqual(self.outcome(fake, "--max-attempts", "1"),
                         (3, ["closed_book: summary exit=3 planned=4 done=3 exhausted=1 failed=1 stop=none"]))

    def test_completed_run_with_a_400_key_exits_3(self):
        fake, _ = client(api_error(400), response())
        self.assertEqual(self.outcome(fake),
                         (3, ["closed_book: summary exit=3 planned=4 done=3 exhausted=0 failed=1 stop=none"]))

    def test_completed_run_with_a_400_key_and_an_exhausted_key_exits_3(self):
        fake, _ = client(api_error(400), api_error(504), response())
        self.assertEqual(self.outcome(fake, "--max-attempts", "1"),
                         (3, ["closed_book: summary exit=3 planned=4 done=2 exhausted=1 failed=2 stop=none"]))

    def test_no_project_exits_1_with_no_summary(self):
        err, out = io.StringIO(), io.StringIO()
        with (mock.patch.object(cb.genai, "Client", side_effect=AssertionError("client built")),
              mock.patch.object(cb.google.auth, "default", return_value=(SimpleNamespace(quota_project_id=None), None)),
              mock.patch.dict(os.environ, {"GOOGLE_CLOUD_PROJECT": ""}), redirect_stdout(out), redirect_stderr(err)):
            code = cb.main(["--dev", str(self.dev), "--log", str(self.log), "--budget-usd", "1"])
        self.assertEqual((code, out.getvalue(), err.getvalue().splitlines()),
                         (1, "", ["closed_book: no project from GOOGLE_CLOUD_PROJECT, google.auth.default or "
                                  "quota_project_id"]))

    def test_summary_done_counts_only_keys_done_in_this_run(self):
        self.outcome(client(api_error(504), response())[0], "--max-attempts", "1")
        self.assertEqual(self.outcome(client(response())[0]),
                         (0, ["closed_book: summary exit=0 planned=1 done=1 exhausted=0 failed=0 stop=none"]))

    def test_stopped_run_exits_1(self):
        fake, _ = client(ValueError("bad reply"), response())
        self.assertEqual(self.outcome(fake),
                         (1, ["closed_book: summary exit=1 planned=4 done=0 exhausted=0 failed=1 stop=non_retryable_error"]))

    def test_budget_stop_exits_1(self):
        fake, _ = client(response(prompt=1_000_000, candidates=0, thoughts=0))
        self.assertEqual(self.outcome(fake), (1, ["closed_book: summary exit=1 planned=4 done=1 exhausted=0 failed=0 stop=budget"]))

    def test_stopped_run_with_exhausted_keys_exits_with_the_stop_code(self):
        fake, _ = client(api_error(504), ValueError("bad reply"), response())
        self.assertEqual(self.outcome(fake, "--max-attempts", "1"),
                         (1, ["closed_book: summary exit=1 planned=4 done=0 exhausted=1 failed=2 stop=non_retryable_error"]))


# Runs main the way `python -m mnemosyne.generation.closed_book` does, with the client factory and credentials patched;
# argv: repo root, an expression giving (fake client, calls) from this module, then main's arguments.
WRAPPER = """
import os
import sys
from types import SimpleNamespace
from unittest import mock
root = sys.argv.pop(1)
sys.path[:0] = [root + "/src", root + "/tests"]
import test_closed_book as t
fake, _ = eval(sys.argv.pop(1), vars(t))
with (mock.patch.object(t.cb.genai, "Client", return_value=fake),
      mock.patch.object(t.cb.google.auth, "default", return_value=(SimpleNamespace(quota_project_id=None),
                                                                   os.environ.get("WRAPPER_PROJECT", "fake-proj") or None))):
    sys.exit(t.cb.main())
"""


class ProcessExitTest(unittest.TestCase):
    """The real exit status and stderr of main in its own process, in ManifestTest's throwaway repository."""

    setUp, git = ManifestTest.setUp, ManifestTest.git

    def process(self, fake, *args, project="fake-proj"):
        """Return (returncode, stderr lines); project is what google.auth.default returns, "" for none."""
        root = Path(__file__).resolve().parents[1]
        done = subprocess.run([root / ".venv" / "bin" / "python", "-c", WRAPPER, str(root), fake,
                               "--dev", str(self.dev), "--log", str(self.log), "--concurrency", "1", *args],
                              cwd=self.repo, env={**os.environ, "GOOGLE_CLOUD_PROJECT": "", "WRAPPER_PROJECT": project}, capture_output=True,
                              text=True, timeout=120)
        return done.returncode, done.stderr.splitlines()

    def test_clean_run_exits_0_with_the_summary_last(self):
        code, err = self.process("client(response())", "--budget-usd", "1")
        self.assertEqual((code, err[-1:]), (0, ["closed_book: summary exit=0 planned=4 done=4 exhausted=0 failed=0 stop=none"]))

    def test_stopped_run_exits_1_with_the_stop_message_then_the_summary_last(self):
        code, err = self.process("client(ValueError('bad reply'), response())", "--budget-usd", "1")
        self.assertEqual((code, err[-1:]),
                         (1, ["closed_book: summary exit=1 planned=4 done=0 exhausted=0 failed=1 stop=non_retryable_error"]))
        self.assertTrue(err[-2].startswith(f"closed_book: stopped: {self.recs[0]['id']} failed with ValueError"), err)

    def test_run_with_an_exhausted_key_only_exits_3(self):
        code, err = self.process("client(api_error(504), response())", "--budget-usd", "1", "--max-attempts", "1")
        self.assertEqual((code, err[-1:]), (3, ["closed_book: summary exit=3 planned=4 done=3 exhausted=1 failed=1 stop=none"]))

    def test_run_with_a_400_key_only_exits_3(self):
        code, err = self.process("client(api_error(400), response())", "--budget-usd", "1")
        self.assertEqual((code, err[-1:]), (3, ["closed_book: summary exit=3 planned=4 done=3 exhausted=0 failed=1 stop=none"]))

    def test_no_project_exits_1_with_no_summary(self):
        code, err = self.process("client(response())", "--budget-usd", "1", project="")
        self.assertEqual((code, err), (1, ["closed_book: no project from GOOGLE_CLOUD_PROJECT, google.auth.default or "
                                           "quota_project_id"]))

    def test_usage_error_exits_2(self):
        code, err = self.process("client(response())", "--budget-usd", "1", "--no-such-flag")
        self.assertEqual(code, 2)
        self.assertIn("unrecognized arguments: --no-such-flag", err[-1])

    def test_run_that_cannot_start_exits_1_with_no_summary(self):
        code, err = self.process("client(response())")
        self.assertEqual((code, err), (1, ["closed_book: --budget-usd is required for a real run"]))


class CapturedRunTest(RunTestCase):
    """Every closed-book prompt id still sends the captured request configs and writes the captured log lines."""

    RECORDS = [{"id": f"syn-{i}", "question": f"Synthetic question {i}?", "split": "dev", "type": i + 1}
               for i in range(3)]

    def drive(self, pid):
        ok = response(text='{"answer": "a", "abstain": false}', prompt=40, candidates=6, thoughts=2)
        fake, calls = client(api_error(500, "INTERNAL"), ok, api_error(429, "RESOURCE_EXHAUSTED", "slow"), ok)
        log = Path(self.tmp.name) / f"{pid}.jsonl"
        cfg = cb.Config(prompt_id=pid, max_attempts=3, concurrency=1, budget_usd=100.0, **capture.CASES[pid])
        cb.run(self.RECORDS, cfg, fake, log, samples=2, sleep=lambda s: None)
        lines = [re.sub(r'"latency_s": [^,}]+', '"latency_s": "<latency_s>"',
                        re.sub(r'"utc": "[^"]*"', '"utc": "<utc>"', x))
                 for x in log.read_text(encoding="utf-8").splitlines()]
        return [c["config"].model_dump(mode="json", exclude_unset=True) for c in calls], lines

    def test_every_prompt_id_is_captured(self):
        self.assertEqual(set(capture.CASES), set(cb.PROMPTS))

    def test_request_configs_and_log_lines_match_the_capture(self):
        for pid in cb.PROMPTS:
            with self.subTest(pid):
                configs, lines = self.drive(pid)
                self.assertEqual(configs, [{**capture.CONFIG_BASES[pid], "seed": seed}
                                           for seed in capture.CONFIG_SEEDS[pid]])
                self.assertEqual(lines, capture.LOG_LINES[pid])


class GenerateConfigSchemaTest(unittest.TestCase):
    SCHEMA = {"type": "object", "properties": {"z": {"type": "string"}}, "required": ["z"]}

    def config(self, cfg, sample):
        try:
            return cb.generate_config(cfg, sample, self.SCHEMA)
        except TypeError as e:
            self.fail(f"generate_config does not take a schema: {e}")

    def test_the_given_schema_is_sent_as_response_json_schema(self):
        self.assertEqual(self.config(cb.Config(), 0).response_json_schema, self.SCHEMA)

    def test_seed_is_offset_by_the_sample(self):
        self.assertEqual(self.config(cb.Config(seed=5), 2).seed, 7)
        self.assertIsNone(self.config(cb.Config(), 2).seed)

    def test_thinking_config_only_for_a_named_level(self):
        self.assertIsNone(self.config(cb.Config(thinking_level="default"), 0).thinking_config)
        self.assertEqual(self.config(cb.Config(thinking_level="LOW"), 0).thinking_config.thinking_level,
                         types.ThinkingLevel.LOW)


class CallArgumentsTest(unittest.TestCase):
    SCHEMA = {"type": "object", "properties": {"z": {"type": "string"}}, "required": ["z"]}
    ERROR_KEYS = ["utc", "prompt_id", "qid", "sample", "attempt", "model", "location", "seed", "temperature",
                  "thinking_level", "max_output_tokens", "status", "latency_s", "error_class", "error_code",
                  "error_status", "error", "retryable", "usage_present"]
    OK_KEYS = ["utc", "prompt_id", "qid", "sample", "attempt", "model", "location", "seed", "temperature",
               "thinking_level", "max_output_tokens", "status", "latency_s", "model_version", "finish_reason",
               "block_reason", "prompt_tokens", "candidate_tokens", "thought_tokens", "total_tokens",
               "cached_tokens", "cost_usd", "usage_present", "error_class", "text"]

    def send(self, **extra):
        """Call with a 500 retried once; return (request kwargs, log lines)."""
        fake, calls = client(api_error(500), response())
        lines = []
        try:
            cb.call(fake, cb.Config(max_attempts=3), "key-1", "given contents", self.SCHEMA, 0, None,
                    lines.append, lambda s: None, **extra)
        except TypeError as e:
            self.fail(f"call does not take a key, contents, a schema and extra: {e}")
        return calls, lines

    def test_the_given_key_and_contents_are_used(self):
        calls, lines = self.send()
        self.assertEqual([c["contents"] for c in calls], ["given contents"] * 2)
        self.assertEqual([c["config"].response_json_schema for c in calls], [self.SCHEMA] * 2)
        self.assertEqual([x["qid"] for x in lines], ["key-1"] * 2)

    def test_extra_is_merged_into_every_attempt_line_retries_included(self):
        _, lines = self.send(extra={"k": 5, "doc_ids": ["d1", "d2"]})
        self.assertEqual([(x["attempt"], x["status"]) for x in lines], [(1, "error"), (2, "ok")])
        self.assertEqual([(x.get("k"), x.get("doc_ids")) for x in lines], [(5, ["d1", "d2"])] * 2)

    def test_empty_or_missing_extra_adds_no_key(self):
        for extra in ({}, {"extra": {}}):
            with self.subTest(extra):
                _, lines = self.send(**extra)
                self.assertEqual([list(x) for x in lines], [self.ERROR_KEYS, self.OK_KEYS])


class MakeClientTest(unittest.TestCase):
    def make(self, env, default_project, quota):
        make_client = getattr(cb, "make_client", None)
        self.assertIsNotNone(make_client, "closed_book has no make_client")
        creds = SimpleNamespace(quota_project_id=quota)
        with (mock.patch.object(cb.google.auth, "default", return_value=(creds, default_project)) as auth,
              mock.patch.object(cb.genai, "Client", return_value="client") as factory,
              mock.patch.dict(os.environ, {"GOOGLE_CLOUD_PROJECT": env})):
            got = make_client("loc-x")
        auth.assert_called_once_with(scopes=["https://www.googleapis.com/auth/cloud-platform"])
        return got, factory, creds

    def test_project_order_is_environment_then_default_then_quota_project(self):
        for env, default_project, quota, want in (("env-p", "default-p", "quota-p", "env-p"),
                                                  ("", "default-p", "quota-p", "default-p"),
                                                  ("", None, "quota-p", "quota-p")):
            with self.subTest(want):
                got, factory, creds = self.make(env, default_project, quota)
                self.assertEqual(got, ("client", want))
                factory.assert_called_once_with(vertexai=True, project=want, location="loc-x", credentials=creds)

    def test_no_project_creates_no_client(self):
        got, factory, _ = self.make("", None, None)
        self.assertIsNone(got)
        factory.assert_not_called()


class CapturedSubsetTest(unittest.TestCase):
    def test_select_subset_matches_the_capture(self):
        for case in capture.SUBSETS:
            with self.subTest(per_type=case["per_type"], seed=case["seed"]):
                picked = cb.select_subset([dict(r) for r in capture.SYNTHETIC_RECORDS], case["per_type"], case["seed"])
                self.assertEqual([r["id"] for r in picked], case["ids"])


class CapturedDryRunTest(unittest.TestCase):
    """main --dry-run prints the captured plan and estimates, with the dev records loaded as synthetic records."""

    def test_dry_run_stdout_matches_the_capture(self):
        self.assertEqual(set(capture.DRY_RUNS), set(capture.DRY_RUN_ARGS))
        for pid, args in capture.DRY_RUN_ARGS.items():
            with self.subTest(pid), tempfile.TemporaryDirectory() as tmp:
                dev, log, out = Path(tmp) / "absent-dev.jsonl", Path(tmp) / "log.jsonl", io.StringIO()
                with (mock.patch.object(cb, "read_jsonl",
                                        side_effect=lambda p: [dict(r) for r in capture.SYNTHETIC_RECORDS]) as read,
                      mock.patch.object(cb.genai, "Client", side_effect=AssertionError("client built")),
                      mock.patch.object(cb.google.auth, "default", side_effect=AssertionError("auth used")),
                      redirect_stdout(out)):
                    code = cb.main(["--dev", str(dev), "--log", str(log), "--dry-run", *args])
                read.assert_called_once_with(dev)
                self.assertEqual((code, out.getvalue()), (0, capture.DRY_RUNS[pid]))


class RunItemsTest(RunTestCase):
    """The shared run loop applies closed-book's stop rules to items run by a task closure of their own."""

    def run_items(self, task, n=3, **cfg):
        run_items = getattr(cb, "run_items", None)
        self.assertIsNotNone(run_items, "closed_book has no run_items")
        config = cb.Config(**{"max_attempts": 3, "concurrency": 1, "budget_usd": 100.0, **cfg})
        self.ran = []
        return run_items([(f"k{i}", 0, f"item {i}") for i in range(n)], task, config, self.log)

    @staticmethod
    def line(key, sample, attempt=1, status="error", retryable=False, code=400, error_class="ClientError"):
        return {"qid": key, "sample": sample, "attempt": attempt, "status": status, "retryable": retryable,
                "error_code": code, "error_class": error_class, "error": "e", "usage_present": status == "ok"}

    def test_items_run_through_the_task_and_are_logged(self):
        def task(item, sample, write):
            self.ran.append(item)
            write(self.line(item.replace("item ", "k"), sample, status="ok", code=None, error_class=None))
            return 0.5

        summary = self.run_items(task)
        self.assertEqual(self.ran, ["item 0", "item 1", "item 2"])
        self.assertEqual([x["qid"] for x in self.lines()], ["k0", "k1", "k2"])
        self.assertEqual({k: summary[k] for k in ("planned", "submitted", "cost_usd", "attempts", "failed_keys")},
                         {"planned": 3, "submitted": 3, "cost_usd": 1.5, "attempts": 3, "failed_keys": 0})

    def test_budget_stop_and_no_item_starts_after_it(self):
        def task(item, sample, write):
            self.ran.append(item)
            write(self.line(item.replace("item ", "k"), sample, status="ok", code=None, error_class=None))
            return 1.5

        with self.assertRaises(cb.BudgetExceeded) as stop:
            self.run_items(task, n=5, budget_usd=2.0)
        self.assertEqual(self.ran, ["item 0", "item 1"])
        self.assertEqual((stop.exception.summary["submitted"], stop.exception.summary.get("stop_rule")),
                         (2, {"rule": "budget", "value": 3.0}))

    def test_consecutive_failures_stop(self):
        def task(item, sample, write):
            self.ran.append(item)
            for attempt in range(1, 6):
                write(self.line(item.replace("item ", "k"), sample, attempt))
            return 0.0

        with self.assertRaises(cb.RunStopped) as stop:
            self.run_items(task, n=5, max_attempts=5)
        self.assertEqual(self.ran, ["item 0", "item 1", "item 2"])
        self.assertEqual(stop.exception.summary.get("stop_rule"), {"rule": "consecutive_failures", "value": 15})

    def test_429_window_stop(self):
        def task(item, sample, write):
            self.ran.append(item)
            for attempt in range(1, 12):
                write(self.line(item.replace("item ", "k"), sample, attempt, retryable=True, code=429))
            return 0.0

        with self.assertRaises(cb.RunStopped) as stop:
            self.run_items(task, max_attempts=20)
        self.assertEqual(self.ran, ["item 0"])
        self.assertEqual(stop.exception.summary.get("stop_rule"), {"rule": "429_window", "value": 11})

    def test_non_retryable_error_line_stop(self):
        def task(item, sample, write):
            self.ran.append(item)
            write(self.line(item.replace("item ", "k"), sample, code=None, error_class="ValueError"))
            return 0.0

        with self.assertRaises(cb.RunStopped) as stop:
            self.run_items(task)
        self.assertEqual(self.ran, ["item 0"])
        self.assertEqual(stop.exception.summary.get("stop_rule"), {"rule": "non_retryable_error", "value": "ValueError"})

    def test_task_exception_stop(self):
        def task(item, sample, write):
            self.ran.append(item)
            raise LookupError("worker state lost")

        with self.assertRaises(cb.RunStopped) as stop:
            self.run_items(task)
        self.assertEqual(self.ran, ["item 0"])
        self.assertEqual((stop.exception.summary.get("stop_rule"), stop.exception.summary["failed_key_list"]),
                         ({"rule": "non_retryable_error", "value": "LookupError"}, [["k0", 0, "no line"]]))


class SelectKeysTest(unittest.TestCase):
    def select_keys(self, *args):
        select_keys = getattr(cb, "select_keys", None)
        self.assertIsNotNone(select_keys, "closed_book has no select_keys")
        return select_keys(*args)

    def test_selection_by_key_and_type_pairs_equals_the_capture(self):
        pairs = [(r["id"], r["type"]) for r in capture.SYNTHETIC_RECORDS]
        for case in capture.SUBSETS:
            with self.subTest(per_type=case["per_type"], seed=case["seed"]):
                self.assertEqual(self.select_keys(pairs, case["per_type"], case["seed"]), case["ids"])

    def test_too_few_keys_of_a_type_raises(self):
        pairs = [(r["id"], r["type"]) for r in capture.SYNTHETIC_RECORDS]
        try:
            self.select_keys(pairs, 4, 0)
        except ValueError as e:
            self.assertIn("type 9 has 3", str(e))
        else:
            self.fail("no ValueError for a type with too few keys")


class DryRunCostTest(unittest.TestCase):
    def dry_run_cost(self, *args):
        dry_run_cost = getattr(cb, "dry_run_cost", None)
        self.assertIsNotNone(dry_run_cost, "closed_book has no dry_run_cost")
        return dry_run_cost(*args)

    def test_reproduces_the_captured_dry_run_numbers(self):
        questions = {r["id"]: r["question"] for r in capture.SYNTHETIC_RECORDS}
        for pid, out in capture.DRY_RUNS.items():
            with self.subTest(pid):
                planned = [x.split("\t")[1] for x in out.splitlines() if x.startswith(f"{pid}\t")]
                cfg = json.loads(next(x for x in out.splitlines() if x.startswith("config: "))[len("config: "):])
                per_call_in = [max(len(cb.PROMPTS[pid][0].format(question=questions[q])) / 4, cb.MIN_INPUT_TOKENS)
                               for q in planned]
                estimate, ceiling, per_call = self.dry_run_cost(per_call_in, cfg["max_output_tokens"])
                self.assertIn(f"estimated cost USD: {estimate:.4f} (", out)
                self.assertIn(f"ceiling cost USD: {ceiling:.4f} (", out)
                self.assertIn(f"{cfg['concurrency']} x {per_call:.4f} = {cfg['concurrency'] * per_call:.4f} ", out)

    def test_no_items_cost_nothing_and_the_per_call_ceiling_uses_the_input_floor(self):
        estimate, ceiling, per_call = self.dry_run_cost([], 8192)
        self.assertEqual((estimate, ceiling), (0.0, 0.0))
        self.assertAlmostEqual(per_call, (cb.MIN_INPUT_TOKENS * 1.50 + 8192 * 7.50) / 1e6, places=12)


class CreateManifestTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.log = Path(tmp.name) / "out" / "log.jsonl"

    def create(self, fields):
        create_manifest = getattr(cb, "create_manifest", None)
        self.assertIsNotNone(create_manifest, "closed_book has no create_manifest")
        return create_manifest(self.log, fields)

    def test_returns_index_1_then_2_and_writes_each_manifest(self):
        self.assertEqual((self.create({"n": 1}), self.create({"n": 2})), (1, 2))
        self.assertEqual({p.name: p.read_text() for p in self.log.parent.iterdir()},
                         {"log.manifest-1.json": '{\n  "n": 1\n}\n', "log.manifest-2.json": '{\n  "n": 2\n}\n'})

    def test_refuses_to_overwrite_an_existing_manifest(self):
        self.log.parent.mkdir()
        kept = self.log.parent / "log.manifest-2.json"
        kept.write_text("kept\n")
        try:
            self.create({"n": 1})
        except FileExistsError:
            pass
        else:
            self.fail("an existing manifest was overwritten")
        self.assertEqual(kept.read_text(), "kept\n")


class ExtraFieldTest(RunTestCase):
    def test_extra_overlapping_a_line_field_raises_before_any_request_naming_keys_only(self):
        fake, calls = client(response())
        written = []
        cfg = cb.Config(max_attempts=1, budget_usd=1.0, seed=3)
        for extra in ({"qid": "VALUE-Q", "seed": 98765, "k": 2}, {"sample": 4}, {"prompt_id": "VALUE-P"}):
            with self.subTest(extra=sorted(extra)):
                try:
                    cb.call(fake, cfg, "q0", "contents", cb.SCHEMA, 0, None, written.append, self.sleeps.append,
                            extra)
                except ValueError as e:
                    message = str(e)
                else:
                    self.fail("no ValueError for an extra field that overlaps a line field")
                for key in set(extra) - {"k"}:
                    self.assertIn(key, message)
                    self.assertNotIn(str(extra[key]), message)
        self.assertEqual((calls, written), ([], []))

    def test_extra_with_new_fields_is_added_to_every_attempt_line(self):
        fake, calls = client(api_error(503), response())
        cfg = cb.Config(max_attempts=2, budget_usd=1.0)
        written = []
        cb.call(fake, cfg, "q0", "contents", cb.SCHEMA, 0, None, written.append, self.sleeps.append, {"k": 2})
        self.assertEqual([(x["attempt"], x["k"]) for x in written], [(1, 2), (2, 2)])


class RunItemsBudgetTest(RunTestCase):
    def test_run_items_without_budget_raises_before_any_task(self):
        started = []

        def task(item, sample, write):
            started.append(item)
            return 0.0

        raised = None
        try:
            cb.run_items([("q0", 0, "item")], task, cb.Config(budget_usd=None), self.log)
        except Exception as e:
            raised = e
        self.assertIsInstance(raised, ValueError, "run_items did not raise the budget ValueError")
        self.assertIn("budget_usd is required", str(raised))
        self.assertEqual(started, [])
        self.assertFalse(self.log.exists(), "run_items opened the log without a budget")


if __name__ == "__main__":
    unittest.main()
