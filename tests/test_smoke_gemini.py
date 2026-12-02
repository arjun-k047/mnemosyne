"""Unit tests for project resolution and exit codes in scripts/smoke_gemini.py using fakes (no network)."""

import importlib.util
import io
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from pathlib import Path
from unittest import mock
from types import SimpleNamespace

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "smoke_gemini.py"
spec = importlib.util.spec_from_file_location("smoke_gemini", SCRIPT)
smoke = importlib.util.module_from_spec(spec)
spec.loader.exec_module(smoke)


class ResolveProjectTest(unittest.TestCase):
    def test_environment_variable_wins(self):
        creds = SimpleNamespace(quota_project_id="quota-p")
        got = smoke.resolve_project(creds, "adc-p", {"GOOGLE_CLOUD_PROJECT": "env-p"})
        self.assertEqual(got, "env-p")

    def test_default_project_when_no_environment_variable(self):
        creds = SimpleNamespace(quota_project_id="quota-p")
        self.assertEqual(smoke.resolve_project(creds, "adc-p", {}), "adc-p")

    def test_quota_project_when_nothing_else(self):
        creds = SimpleNamespace(quota_project_id="quota-p")
        self.assertEqual(smoke.resolve_project(creds, None, {"GOOGLE_CLOUD_PROJECT": ""}), "quota-p")

    def test_none_when_no_source_has_a_project(self):
        # Service-account and other credential types may lack the attribute entirely.
        self.assertIsNone(smoke.resolve_project(SimpleNamespace(), None, {}))
        self.assertIsNone(smoke.resolve_project(SimpleNamespace(quota_project_id=None), None, {}))


class ExitCodeTest(unittest.TestCase):
    def run_main(self, generate_content):
        questions = [{"id": f"q{i}", "question": "?", "type": 1, "split": "dev"} for i in range(10)]
        client = SimpleNamespace(models=SimpleNamespace(generate_content=generate_content))
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            stack.enter_context(mock.patch.object(smoke, "LOG", Path(tmp) / "smoke.jsonl"))
            stack.enter_context(mock.patch.object(smoke, "pick_questions", return_value=questions))
            stack.enter_context(
                mock.patch.object(smoke.google.auth, "default", return_value=(SimpleNamespace(), "p"))
            )
            stack.enter_context(mock.patch.object(smoke.genai, "Client", return_value=client))
            stack.enter_context(redirect_stdout(io.StringIO()))
            return smoke.main()

    def test_permission_denied_exits_non_zero(self):
        def deny(**_):
            raise smoke.errors.ClientError(403, {"error": {"status": "PERMISSION_DENIED", "message": "denied"}})

        # Exactly 1: a None return would also be "not 0" yet makes sys.exit report success.
        self.assertEqual(self.run_main(deny), 1)

    def test_successful_run_exits_zero(self):
        usage = SimpleNamespace(prompt_token_count=1, candidates_token_count=1, thoughts_token_count=0)
        response = SimpleNamespace(
            text='{"answer": "x", "abstain": false}', usage_metadata=usage, model_version="m"
        )
        self.assertEqual(self.run_main(lambda **_: response), 0)


if __name__ == "__main__":
    unittest.main()
