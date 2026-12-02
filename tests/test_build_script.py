"""End-to-end test of scripts/build_documents.py on the synthetic inputs."""

import hashlib
import importlib.util
import json
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import synthetic
from mnemosyne.ingest.documents import ATTACK_PATH, KEV_PATH, NVD_DIR

ROOT = Path(__file__).resolve().parents[1]
# scripts/ is not a package, so the script is loaded from its file path.
spec = importlib.util.spec_from_file_location("build_documents", ROOT / "scripts" / "build_documents.py")
build_documents = importlib.util.module_from_spec(spec)
spec.loader.exec_module(build_documents)


def write(root, rel, data):
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(data).encode()
    path.write_bytes(body)
    return hashlib.sha256(body).hexdigest()


class BuildScriptTests(unittest.TestCase):
    def test_writes_outputs_and_provenance_log(self):
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, tmp)
        # The log directory is left uncreated: runs/ is gitignored, so a fresh checkout has none.
        inp, out, logs = tmp / "in", tmp / "out", tmp / "logs"
        page = NVD_DIR + "/page_0000.json"
        write(inp, "data/manifest.json", {"sources": [
            {"path": ATTACK_PATH, "sha256": write(inp, ATTACK_PATH, synthetic.bundle())},
            {"path": KEV_PATH, "sha256": write(inp, KEV_PATH, synthetic.kev())},
            {"path": NVD_DIR + "/", "pages": [
                {"file": "page_0000.json", "sha256": write(inp, page, {"vulnerabilities": synthetic.nvd()})}]},
        ]})
        # Tokenizers and the nested pytest run are replaced: the first needs the HF cache, the second would recurse.
        with mock.patch.object(build_documents, "load_cached_tokenizer", return_value=lambda t: len(t.split())), \
                mock.patch.object(build_documents, "pytest_counts", return_value={}):
            try:
                log_path = build_documents.main(inp, out, logs)
            except FileNotFoundError as e:
                self.fail(f"missing log directory was not created: {e}")

        self.assertEqual(sorted(p.name for p in out.iterdir()), ["documents.jsonl", "relationships.jsonl"])
        self.assertEqual(len((out / "documents.jsonl").read_text().splitlines()), 15)
        self.assertEqual(log_path.parent, logs)
        log = json.loads(log_path.read_text())
        self.assertRegex(log["head"], r"^[0-9a-f]{40}$")
        self.assertIsInstance(log.get("git_dirty"), bool)
        expected = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "src").rglob("*")
                          if p.is_file() and "__pycache__" not in p.parts) + ["scripts/build_documents.py"]
        self.assertEqual(sorted(log.get("source_sha256", {})), sorted(expected))
        self.assertEqual(log["source_sha256"]["scripts/build_documents.py"],
                         hashlib.sha256((ROOT / "scripts" / "build_documents.py").read_bytes()).hexdigest())
        self.assertEqual(log["outputs"][str(out / "documents.jsonl")]["lines"], 15)


class GitDirtyTests(unittest.TestCase):
    def dirty(self, *lines):
        done = subprocess.CompletedProcess([], 0, stdout="".join(f"{line}\n" for line in lines), stderr="")
        with mock.patch.object(build_documents.subprocess, "run", return_value=done):
            return build_documents.git_dirty()

    def test_untracked_files_outside_code_dirs_are_clean(self):
        self.assertFalse(self.dirty("?? THIRD_PARTY_NOTICES.md"))
        self.assertFalse(self.dirty("?? srcnotes.txt", "?? docs/scripts/x.py"))
        self.assertFalse(self.dirty())

    def test_untracked_files_under_code_dirs_are_dirty(self):
        for line in ("?? src/mnemosyne/new.py", "?? scripts/x.py", "?? tests/test_x.py", '?? "src/a b.py"'):
            with self.subTest(line=line):
                self.assertTrue(self.dirty("?? THIRD_PARTY_NOTICES.md", line))

    def test_tracked_changes_anywhere_are_dirty(self):
        for line in (" M README.md", "M  pyproject.toml", " D LICENSE", "R  old.py -> new.py", "A  infra/x"):
            with self.subTest(line=line):
                self.assertTrue(self.dirty(line))


class PytestCountsTests(unittest.TestCase):
    def test_empty_stdout_raises_with_returncode_and_stderr(self):
        # A conftest import error makes pytest exit 4 with nothing on stdout.
        done = subprocess.CompletedProcess([], 4, stdout="", stderr="ImportError while loading conftest")
        with mock.patch.object(build_documents.subprocess, "run", return_value=done):
            with self.assertRaises(Exception) as cm:
                build_documents.pytest_counts()
        self.assertIsInstance(cm.exception, RuntimeError)
        self.assertIn("returncode 4", str(cm.exception))
        self.assertIn("ImportError while loading conftest", str(cm.exception))
