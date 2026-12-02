"""Tests for the offline fusion runner on invented run logs and rows, written through the real harness writers."""

import contextlib
import hashlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path

from mnemosyne.eval import retrieval_run
from mnemosyne.retrieval.fusion import TIE_RULE

REPO = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("run_fusion", REPO / "scripts" / "run_fusion.py")
run_fusion = importlib.util.module_from_spec(spec)
spec.loader.exec_module(run_fusion)

ROWS = [{"key": "k1", "type": 2, "group": "2", "query": "q1", "gold": ["a"]},
        {"key": "k2", "type": 3, "group": "3", "query": "q2", "gold": ["d"]}]
LOGS = {"exact-id": [["p"], ["x", "d"]],
        "bm25": [["a", "b", "p"], ["c", "d"]],
        "dense-bge": [["b", "c"], ["d"]],
        "dense-qwen3": [["c", "a"], ["e", "c"]]}
# k0=60, r1=1/61, r2=1/62, r3=1/63. Row k1: bm25 a r1, b r2, p r3; bge b r1, c r2; qwen3 c r1, a r2. Row k2:
# bm25 c r1, d r2; bge d r1; qwen3 e r1, c r2. All three lists give a, b, c in k1 and c, d in k2 equal scores.
EXPECTED = {"fuse-primary": [["p", "a", "b", "c"], ["x", "d", "c", "e"]],
            "fuse-pin-bm25": [["p", "a", "b"], ["x", "d", "c"]],
            "fuse-pin-bm25-qwen3": [["p", "a", "c", "b"], ["x", "d", "c", "e"]],
            "fuse-pin-bm25-bge": [["p", "b", "a", "c"], ["x", "d", "c"]],
            "fuse-rrf3-unpinned": [["a", "b", "c", "p"], ["c", "d", "e"]],
            "fuse-pin-rrf3-scored": [["p", "a", "b", "c"], ["d", "x", "c", "e"]]}
EXT = {d: d.upper() for d in "abcdepx"}


def write_log(path: Path, keys: list[str], lists: list[list[str]]) -> str:
    """A run log as retrieval_run.write_run lays it out; returns its sha256 prefix."""
    lines = [{"header": {"retriever": path.stem}}] + [{"key": k, "type": 2, "ranked": r} for k, r in zip(keys, lists)]
    path.write_text("".join(json.dumps(x) + "\n" for x in lines), encoding="utf-8")
    return hashlib.sha256(path.read_bytes()).hexdigest()[:8]


def quiet(fn, *args, **kwargs):
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        return fn(*args, **kwargs)


class ArgumentTests(unittest.TestCase):
    def test_unknown_variant_exits_2(self):
        with self.assertRaises(SystemExit) as cm:
            quiet(run_fusion.main, ["--variant", "fuse-nope", "--exact-id-log", "x.jsonl"])
        self.assertEqual(cm.exception.code, 2)

    def test_missing_exact_id_log_exits_2(self):
        with self.assertRaises(SystemExit) as cm:
            quiet(run_fusion.main, ["--variant", "fuse-primary"])
        self.assertEqual(cm.exception.code, 2)


class ConstantTests(unittest.TestCase):
    def test_input_logs_and_prefixes(self):
        self.assertEqual(run_fusion.INPUTS, {
            "bm25": (Path("runs/retrieval-bm25-20261107T155556Z.jsonl"), "da1efde7"),
            "dense-bge": (Path("runs/retrieval-dense-bge-20261108T082202Z.jsonl"), "3a48bf13"),
            "dense-qwen3": (Path("runs/retrieval-dense-qwen3-20261108T082256Z.jsonl"), "4d1c439d")})

    def test_variants(self):
        three = ("bm25", "dense-bge", "dense-qwen3")
        self.assertEqual(run_fusion.VARIANTS, {
            "fuse-primary": (True, three, False), "fuse-pin-bm25": (True, ("bm25",), False),
            "fuse-pin-bm25-qwen3": (True, ("bm25", "dense-qwen3"), False),
            "fuse-pin-bm25-bge": (True, ("bm25", "dense-bge"), False),
            "fuse-rrf3-unpinned": (False, three, False), "fuse-pin-rrf3-scored": (True, three, True)})


class EndToEndTests(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(self._tmp_dir())
        self.runs = self.tmp / "runs"
        self.ext = dict(EXT)
        self.runs.mkdir()
        self.paths = {name: self.tmp / f"{name}.jsonl" for name in LOGS}
        self.inputs = {name: (self.paths[name], write_log(self.paths[name], ["k1", "k2"], LOGS[name]))
                       for name in ("bm25", "dense-bge", "dense-qwen3")}
        write_log(self.paths["exact-id"], ["k1", "k2"], LOGS["exact-id"])

    def _tmp_dir(self) -> str:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return tmp.name

    def load(self):
        return [dict(r) for r in ROWS], self.ext, {"dev.jsonl": "h"}

    def go(self, variant: str) -> tuple[list[dict], dict]:
        argv = ["--variant", variant, "--exact-id-log", str(self.paths["exact-id"])]
        quiet(run_fusion.main, argv, inputs=self.inputs, load=self.load, runs_dir=self.runs)
        written = sorted(p.name for p in self.runs.glob(f"retrieval-{variant}-*"))
        self.assertEqual([Path(n).suffix for n in written], [".json", ".jsonl"])
        log, summary = (self.runs / n for n in reversed(written))
        return [json.loads(x) for x in log.read_text().splitlines()], json.loads(summary.read_text())

    def test_fused_lists_and_summary_per_variant(self):
        for variant, want in EXPECTED.items():
            with self.subTest(variant=variant):
                lines, summary = self.go(variant)
                self.assertEqual([x["ranked"] for x in lines[1:]], want)
                self.assertEqual([x["key"] for x in lines[1:]], ["k1", "k2"])
                expected = iter(want)
                results = retrieval_run.run(lambda q: next(expected), self.load()[0], self.ext)
                self.assertEqual(summary["groups"], json.loads(json.dumps(retrieval_run.summarise(results))))

    def test_header_records_inputs_and_rule(self):
        lines, summary = self.go("fuse-pin-rrf3-scored")
        head = lines[0]["header"]
        self.assertEqual(summary["header"], head)
        self.assertEqual((head["retriever"], head["tie_rule"], head["sha256"]),
                         ("fuse-pin-rrf3-scored", TIE_RULE, {"dev.jsonl": "h"}))
        sha = {n: hashlib.sha256(p.read_bytes()).hexdigest() for n, p in self.paths.items()}
        self.assertEqual(head["extra"], {
            "variant": "fuse-pin-rrf3-scored", "k0": 60, "depth": 100, "pinned_ordered_by_score": True,
            "tie_rule": TIE_RULE, "pinned": True,
            "inputs": {n: {"path": str(self.paths[n]), "sha256": sha[n]} for n in LOGS}})

    def test_unpinned_header_has_no_exact_id_input(self):
        head = self.go("fuse-rrf3-unpinned")[0][0]["header"]
        self.assertEqual(set(head["extra"]["inputs"]), {"bm25", "dense-bge", "dense-qwen3"})
        self.assertIs(head["extra"]["pinned_ordered_by_score"], False)

    def test_header_states_whether_exact_id_documents_were_pinned(self):
        for variant in run_fusion.VARIANTS:
            with self.subTest(variant=variant):
                head = self.go(variant)[0][0]["header"]
                unpinned = variant == "fuse-rrf3-unpinned"
                self.assertIs(head["extra"].get("pinned"), not unpinned)
                self.assertEqual(head["extra"]["tie_rule"], head["tie_rule"])
                if unpinned:
                    self.assertNotIn("pinned first", head["tie_rule"])
                    self.assertEqual(head["tie_rule"], "RRF score sum 1/(60+rank) over the input lists, equal scores"
                                                       " by doc_id ascending; no exact-id documents pinned")
                else:
                    self.assertEqual(head["tie_rule"], TIE_RULE)

    def test_refuses_a_log_whose_sha256_prefix_differs(self):
        for name in self.inputs:
            with self.subTest(name=name):
                inputs = self.inputs | {name: (self.paths[name], "00000000")}
                with self.assertRaisesRegex(ValueError, "sha256"):
                    quiet(run_fusion.main, ["--variant", "fuse-primary", "--exact-id-log",
                                            str(self.paths["exact-id"])], inputs=inputs, load=self.load,
                          runs_dir=self.runs)
                self.assertEqual(list(self.runs.iterdir()), [])

    def test_refuses_a_log_whose_row_keys_differ(self):
        for name in ("bm25", "dense-bge", "dense-qwen3", "exact-id"):
            for keys in (["k2", "k1"], ["k1"]):
                with self.subTest(name=name, keys=keys):
                    path = self.tmp / f"bad-{name}-{len(keys)}.jsonl"
                    prefix = write_log(path, keys, LOGS[name])
                    inputs = self.inputs | ({name: (path, prefix)} if name in self.inputs else {})
                    exact = path if name == "exact-id" else self.paths["exact-id"]
                    with self.assertRaisesRegex(ValueError, "row keys"):
                        quiet(run_fusion.main, ["--variant", "fuse-primary", "--exact-id-log", str(exact)],
                              inputs=inputs, load=self.load, runs_dir=self.runs)
                    self.assertEqual(list(self.runs.iterdir()), [])

    def test_refuses_a_log_without_a_header_line(self):
        path = self.tmp / "headless.jsonl"
        path.write_text("".join(json.dumps({"key": k, "type": 2, "ranked": []}) + "\n" for k in ("x", "k1", "k2")))
        inputs = self.inputs | {"bm25": (path, hashlib.sha256(path.read_bytes()).hexdigest()[:8])}
        with self.assertRaisesRegex(ValueError, "header"):
            quiet(run_fusion.main, ["--variant", "fuse-pin-bm25", "--exact-id-log", str(self.paths["exact-id"])],
                  inputs=inputs, load=self.load, runs_dir=self.runs)

    def test_run_log_holds_at_most_depth_ids_per_row(self):
        for name in self.inputs:
            lists = [[f"{name}-{j:03}" for j in range(100)], [f"{name}-{j:03}" for j in range(100)]]
            self.inputs[name] = (self.paths[name], write_log(self.paths[name], ["k1", "k2"], lists))
            self.ext.update({d: d for d in lists[0]})
        write_log(self.paths["exact-id"], ["k1", "k2"], [["p", "x"], []])
        lines, _ = self.go("fuse-primary")
        self.assertEqual([len(x["ranked"]) for x in lines[1:]], [100, 100])
        self.assertEqual(lines[1]["ranked"][:2], ["p", "x"])


if __name__ == "__main__":
    unittest.main()
