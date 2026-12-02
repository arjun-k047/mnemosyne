"""Fetch every NVD CVE record flagged as being in CISA KEV, page by page, byte-for-byte.

Queries the NVD CVE API 2.0 with the ``hasKev`` filter and no API key, asking for gzip.
Each successful response body, after gzip decoding, is written unchanged to
``<out_dir>/page_NNNN.json``; one JSON line per request (successful or not) is appended
to ``<out_dir>/requests.jsonl`` with the request URL, the UTC fetch timestamp, the HTTP
status, the Content-Encoding, the bytes received on the wire, the decoded body size and
the decoded body's sha256.

Rate limiting follows NVD's public guidance for keyless clients (5 requests per rolling
30 s): at least 7 s between requests, longer when the server sends Retry-After in seconds
or as an HTTP date; a Retry-After of more than 300 s ends the run instead. After
three consecutive 403, 429 or 5xx responses or failed transfers the script exits instead
of retrying further. A transfer that is cut short, or a gzip stream that does not decode
to its end, is a failed transfer.

The page size starts at 100, small enough that a page arrives in one short transfer; if
the first request is rejected with another 4xx status or its body is cut short, the
smaller size is tried.

Usage:
    python3 scripts/fetch_nvd_kev.py data/raw/nvd
"""

import datetime
import email.utils
import gzip
import hashlib
import http.client
import json
import ssl
import sys
import time
import urllib.error
import urllib.request
import zlib
from pathlib import Path

BASE_URL = "https://services.nvd.nist.gov/rest/json/cves/2.0"
PAGE_SIZES = (100, 50)
MIN_INTERVAL_S = 7.0
MAX_CONSECUTIVE_FAILURES = 3
MAX_RETRY_AFTER_S = 300.0
RETRYABLE = {403, 429}
USER_AGENT = (f"mnemosyne-ingest/0.0 (+https://github.com/arjun-k047/mnemosyne-dev) "
              f"python-urllib/{sys.version_info.major}.{sys.version_info.minor}")


def get(url: str) -> tuple[int, bytes, str | None, str | None, int]:
    """Return (status, decoded body, Retry-After, Content-Encoding, wire bytes) for a GET.

    HTTP error statuses are returned, not raised. A transfer cut short, a dropped
    connection, a malformed response or a gzip body that fails to decode is reported as
    status 0 with an empty body, so it counts as a failed attempt rather than a page.
    """
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT, "Accept-Encoding": "gzip"})
    try:
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                status, raw, headers = resp.status, resp.read(), resp.headers
        except urllib.error.HTTPError as e:
            status, raw, headers = e.code, e.read(), e.headers
        encoding = headers.get("Content-Encoding")
        body = gzip.decompress(raw) if encoding == "gzip" else raw
        return status, body, headers.get("Retry-After"), encoding, len(raw)
    except (http.client.HTTPException, urllib.error.URLError, ConnectionError, TimeoutError,
            EOFError, zlib.error, gzip.BadGzipFile, ssl.SSLError) as e:
        print(f"transfer failed for {url}: {e!r}", file=sys.stderr)
        return 0, b"", None, None, 0


def main(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "requests.jsonl").open("a") as log:
        sizes = list(PAGE_SIZES)
        start, total, page_no, failures, last_request = 0, None, 0, 0, 0.0
        wait = 0.0
        seen: set[str] = set()

        while total is None or start < total:
            time.sleep(max(0.0, last_request + max(MIN_INTERVAL_S, wait) - time.monotonic()))
            url = f"{BASE_URL}?hasKev&resultsPerPage={sizes[0]}&startIndex={start}"
            last_request = time.monotonic()
            fetched_at = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
            status, body, retry_after, encoding, wire_bytes = get(url)
            entry = {"url": url, "fetched_at": fetched_at, "status": status,
                     "content_encoding": encoding, "wire_bytes": wire_bytes,
                     "body_bytes": len(body), "sha256": hashlib.sha256(body).hexdigest()}
            # isdigit() alone accepts Unicode digits such as "²", which float() rejects.
            if retry_after and retry_after.isascii() and retry_after.isdigit():
                wait = float(retry_after)
            elif retry_after:
                # RFC 9110 also allows an HTTP-date; a value that is neither is ignored.
                try:
                    until = email.utils.parsedate_to_datetime(retry_after)
                    wait = (until - datetime.datetime.now(datetime.UTC)).total_seconds()
                except (TypeError, ValueError):
                    wait = 0.0
            else:
                wait = 0.0

            if status == 200:
                entry["file"] = f"page_{page_no:04d}.json"
                (out_dir / entry["file"]).write_bytes(body)
            # Logged before anything below can end the run, so every response leaves a line.
            log.write(json.dumps(entry) + "\n")
            log.flush()
            print(json.dumps(entry), file=sys.stderr)
            if wait > MAX_RETRY_AFTER_S:
                sys.exit(f"stopping: Retry-After {retry_after!r} asks for {wait:.0f} s, "
                         f"more than {MAX_RETRY_AFTER_S:.0f} s")

            if status == 200:
                failures = 0
                data = json.loads(body)
                total = data["totalResults"]
                ids = [v["cve"]["id"] for v in data["vulnerabilities"]]
                if not ids and start < total:
                    sys.exit(f"empty page at startIndex={start} with totalResults={total}")
                seen.update(ids)
                start += len(ids)
                page_no += 1
            elif total is None and len(sizes) > 1 and (status == 0 or 400 <= status < 500
                                                       and status not in RETRYABLE):
                # Only the opening request can reveal that the page size itself is unacceptable,
                # either by an explicit rejection or by a body too large to arrive intact.
                failures += status == 0
                sizes.pop(0)
            elif status in RETRYABLE or status >= 500 or status == 0:
                failures += 1
            else:
                sys.exit(f"HTTP {status} for {url}: {body[:300]!r}")

            if failures >= MAX_CONSECUTIVE_FAILURES:
                sys.exit(f"stopping after {failures} consecutive failures (last HTTP {status})")

    if len(seen) != total:
        sys.exit(f"collected {len(seen)} unique CVE ids but totalResults was {total}")
    print(f"totalResults={total} pages={page_no} unique_ids={len(seen)}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("usage: fetch_nvd_kev.py OUT_DIR")
    main(Path(sys.argv[1]))
