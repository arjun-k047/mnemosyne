"""Unit tests for scripts/fetch_nvd_kev.py using mocked HTTP responses (no network)."""

import datetime
import email.utils
import gzip
import http.client
import importlib.util
import json
import ssl
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "fetch_nvd_kev.py"
spec = importlib.util.spec_from_file_location("fetch_nvd_kev", SCRIPT)
fetch = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fetch)

NOW = datetime.datetime(2026, 10, 24, 7, 0, 0, tzinfo=datetime.UTC)


class FrozenDateTime(datetime.datetime):
    @classmethod
    def now(cls, tz=None):
        return NOW.astimezone(tz) if tz else NOW.replace(tzinfo=None)


class FakeResponse:
    """Minimal stand-in for the object urlopen returns, used as a context manager."""

    def __init__(self, raw: bytes, headers: dict, status: int = 200, read_error: Exception | None = None):
        self.status, self._raw, self.headers, self._err = status, raw, headers, read_error

    def read(self) -> bytes:
        if self._err:
            raise self._err
        return self._raw

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


def page(ids: list[str], total: int) -> bytes:
    return json.dumps({"totalResults": total, "vulnerabilities": [{"cve": {"id": i}} for i in ids]}).encode()


class GetTests(unittest.TestCase):
    def test_gzip_body_is_decoded_and_wire_bytes_are_compressed_size(self):
        body = page(["CVE-2021-0001"], 1)
        raw = gzip.compress(body)
        resp = FakeResponse(raw, {"Content-Encoding": "gzip"})
        with mock.patch.object(fetch.urllib.request, "urlopen", return_value=resp):
            status, decoded, _, encoding, wire = fetch.get("https://example.invalid/")
        self.assertEqual((status, decoded, encoding, wire), (200, body, "gzip", len(raw)))

    def test_truncated_transfer_is_status_zero(self):
        err = http.client.IncompleteRead(b"partial", 100)
        resp = FakeResponse(b"", {}, read_error=err)
        with mock.patch.object(fetch.urllib.request, "urlopen", return_value=resp):
            self.assertEqual(fetch.get("https://example.invalid/"), (0, b"", None, None, 0))

    def test_malformed_http_response_is_status_zero(self):
        for err in (http.client.BadStatusLine("garbage"), http.client.LineTooLong("header line")):
            with self.subTest(error=type(err).__name__):
                with mock.patch.object(fetch.urllib.request, "urlopen", side_effect=err):
                    self.assertEqual(fetch.get("https://example.invalid/"), (0, b"", None, None, 0))

    def test_truncated_gzip_stream_is_status_zero(self):
        raw = gzip.compress(page(["CVE-2021-0001"], 1))[:-12]
        resp = FakeResponse(raw, {"Content-Encoding": "gzip"})
        with mock.patch.object(fetch.urllib.request, "urlopen", return_value=resp):
            self.assertEqual(fetch.get("https://example.invalid/")[0], 0)


class MainTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.out = Path(tmp.name)
        patcher = mock.patch.object(fetch.time, "sleep")
        self.sleep = patcher.start()
        self.addCleanup(patcher.stop)
        # A frozen clock makes each sleep equal to the full wait the script chose.
        clock = mock.patch.object(fetch.time, "monotonic", return_value=1000.0)
        clock.start()
        self.addCleanup(clock.stop)
        # The wall clock is frozen too, so an HTTP-date Retry-After maps to an exact wait.
        wall = mock.patch.object(fetch, "datetime", SimpleNamespace(datetime=FrozenDateTime, UTC=datetime.UTC))
        wall.start()
        self.addCleanup(wall.stop)

    def sleeps(self) -> list[float]:
        return [c.args[0] for c in self.sleep.call_args_list]

    def run_main(self, replies: list[tuple]) -> tuple[list[dict], str | None]:
        """Run main in a fresh directory; return its request log and exit message, if any."""
        self.sleep.reset_mock()
        out = Path(tempfile.mkdtemp(dir=self.out))
        with mock.patch.object(fetch, "get", side_effect=replies):
            try:
                fetch.main(out)
            except SystemExit as e:
                return self.log(out), str(e)
        return self.log(out), None

    def run_retry_after(self, value: str) -> tuple[list[dict], str | None]:
        """Run a 200, a 429 carrying this Retry-After, then a 200."""
        first = page(["CVE-2021-0001"], 2)
        second = page(["CVE-2021-0002"], 2)
        return self.run_main([(200, first, None, None, len(first)), (429, b"", value, None, 0),
                         (200, second, None, None, len(second))])

    def log(self, out: Path | None = None) -> list[dict]:
        path = (out or self.out) / "requests.jsonl"
        return [json.loads(line) for line in path.read_text().splitlines()]

    def test_truncated_transfer_counts_as_failure_then_recovers(self):
        ok = page(["CVE-2021-0001"], 1)
        replies = [(0, b"", None, None, 0), (200, ok, None, None, len(ok))]
        # The first page size is abandoned on a truncated opening request, so only one
        # failure is recorded before the smaller size succeeds.
        with mock.patch.object(fetch, "get", side_effect=replies):
            fetch.main(self.out)
        log = self.log()
        self.assertEqual([e["status"] for e in log], [0, 200])
        self.assertIn("resultsPerPage=50", log[1]["url"])
        self.assertEqual((self.out / "page_0000.json").read_bytes(), ok)

    def test_stops_after_three_consecutive_failures(self):
        first = page(["CVE-2021-0001"], 2)
        replies = [(200, first, None, None, len(first))] + [(0, b"", None, None, 0)] * 5
        with mock.patch.object(fetch, "get", side_effect=replies) as get:
            with self.assertRaises(SystemExit) as cm:
                fetch.main(self.out)
        self.assertIn("3 consecutive failures", str(cm.exception))
        self.assertEqual(get.call_count, 4)
        self.assertEqual([e["status"] for e in self.log()], [200, 0, 0, 0])

    def test_retryable_statuses_count_toward_the_stop(self):
        first = page(["CVE-2021-0001"], 2)
        for status in (403, 429, 500, 503):
            with self.subTest(status=status):
                log, stop = self.run_main([(200, first, None, None, len(first)), (status, b"", "9", None, 0),
                                      (status, b"", None, None, 0), (status, b"", None, None, 0)])
                self.assertIn("3 consecutive failures", stop)
                self.assertEqual([e["status"] for e in log], [200, status, status, status])
                self.assertEqual(self.sleeps(), [0.0, 7.0, 9.0, 7.0])

    def test_http_date_retry_after_sets_the_wait(self):
        when = email.utils.format_datetime(NOW + datetime.timedelta(seconds=60), usegmt=True)
        self.assertEqual(self.run_retry_after(when)[1], None)
        self.assertEqual(self.sleeps()[2], 60.0)

    def test_retry_after_of_exactly_300_seconds_is_honoured(self):
        self.assertEqual(self.run_retry_after("300")[1], None)
        self.assertEqual(self.sleeps()[2], 300.0)

    def test_http_date_retry_after_in_the_past_keeps_normal_spacing(self):
        when = email.utils.format_datetime(NOW - datetime.timedelta(seconds=60), usegmt=True)
        self.assertEqual(self.run_retry_after(when)[1], None)
        self.assertEqual(self.sleeps()[2], 7.0)

    def test_naive_http_date_retry_after_keeps_normal_spacing(self):
        # A "-0000" zone parses to a datetime without tzinfo, which cannot be compared to now.
        self.assertEqual(self.run_retry_after("Sat, 24 Oct 2026 07:01:00 -0000")[1], None)
        self.assertEqual(self.sleeps()[2], 7.0)

    def test_unparseable_retry_after_is_ignored(self):
        for value in ("soon", "²", "nan", "inf", "-5", "1e3"):
            with self.subTest(value=value):
                self.assertEqual(self.run_retry_after(value)[1], None)
                self.assertEqual(self.sleeps()[2], 7.0)

    def test_retry_after_over_300_seconds_stops_the_run_without_sleeping_on_it(self):
        later = email.utils.format_datetime(NOW + datetime.timedelta(seconds=301), usegmt=True)
        for value in ("301", "99999999999", later):
            with self.subTest(value=value):
                log, stop = self.run_retry_after(value)
                self.assertIn(value, stop)
                self.assertEqual([e["status"] for e in log], [200, 429])
                self.assertEqual(self.sleeps(), [0.0, 7.0])

    def test_page_that_ends_the_run_is_logged_first(self):
        first = page(["CVE-2021-0001"], 4)
        cases = {"empty page": (page([], 4), SystemExit), "non-JSON body": (b"<html>maintenance</html>", ValueError),
                 "missing key": (b'{"vulnerabilities": []}', KeyError)}
        for name, (body, error) in cases.items():
            with self.subTest(name):
                self.sleep.reset_mock()
                out = Path(tempfile.mkdtemp(dir=self.out))
                replies = [(200, first, None, None, len(first)), (200, body, None, None, len(body))]
                with mock.patch.object(fetch, "get", side_effect=replies):
                    with self.assertRaises(error):
                        fetch.main(out)
                log = self.log(out)
                self.assertEqual([e["status"] for e in log], [200, 200])
                self.assertEqual(log[1]["file"], "page_0001.json")

    def test_rejected_opening_request_falls_back_to_smaller_page_size(self):
        ok = page(["CVE-2021-0001"], 1)
        replies = [(400, b"bad resultsPerPage", None, None, 18), (200, ok, None, None, len(ok))]
        with mock.patch.object(fetch, "get", side_effect=replies):
            fetch.main(self.out)
        log = self.log()
        self.assertEqual([e["status"] for e in log], [400, 200])
        self.assertIn("resultsPerPage=50", log[1]["url"])

    def test_ssl_error_mid_read_is_logged_and_counted(self):
        first = page(["CVE-2021-0001"], 2)
        responses = [FakeResponse(first, {})] + [
            FakeResponse(b"", {}, read_error=ssl.SSLError("EOF occurred in violation of protocol"))
            for _ in range(3)]
        with mock.patch.object(fetch.urllib.request, "urlopen", side_effect=responses):
            with self.assertRaises(SystemExit) as cm:
                fetch.main(self.out)
        self.assertIn("3 consecutive failures", str(cm.exception))
        self.assertEqual([e["status"] for e in self.log()], [200, 0, 0, 0])


if __name__ == "__main__":
    unittest.main()
