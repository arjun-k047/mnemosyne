"""Unit tests for closed-book run analysis in mnemosyne.eval.analysis and scripts/analyze_closed_book.py."""

import hashlib
import json
import re
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

from mnemosyne.eval.analysis import (BOOT_B, BOOT_SEED, NOT_REPORTABLE, SAMPLES_FROM_CLI, analyze, bootstrap_ci,
                                     paired_diff_ci, render, resamples, wilson)
from mnemosyne.eval.golden import read_jsonl
from mnemosyne.eval.scoring import headline_excluded, object_keys, pair_list_keys, score

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "analyze_closed_book.py"
NO_GIT = not (SCRIPT.parents[1] / ".git").exists()
NEEDS_GIT = unittest.skipIf(NO_GIT, "no .git: the script records git rev-parse HEAD")
DEV_SHA = "a" * 64
CELL = "p/LOW/0.0"


def rec(qid, answer_type="string", gold="Alpha", template="t1_technique_name", behavior="answer", type_=1,
        enumeration=False):
    return {"id": qid, "type": type_, "template_id": template, "answer_type": answer_type, "gold": gold,
            "expected_behavior": behavior, "enumeration": enumeration, "split": "dev"}


ROWS = [rec("a1"), rec("a2", gold="Beta"),
        rec("e1", "string_set", ["X", "Y"], "t2_enum", type_=2, enumeration=True),
        rec("n1", gold=None, template="t7_unknown_cve", behavior="abstain", type_=7),
        rec("n2", gold=None, template="t7_unknown_attack_id", behavior="abstain", type_=7),
        rec("m1", gold={"status": "deprecated"}, template="t7_deprecated_id", behavior="marker", type_=7)]


def text(answer, abstain=False):
    return json.dumps({"answer": answer, "abstain": abstain})


def line(qid, body, status="ok", finish="STOP", sample=0, prompt="p", thinking="LOW", temperature=0.0,
         utc="2026-10-27T00:00:00+00:00"):
    return {"utc": utc, "prompt_id": prompt, "qid": qid, "sample": sample, "thinking_level": thinking,
            "temperature": temperature, "status": status, "finish_reason": finish if status == "ok" else None,
            "text": body if status == "ok" else None}


def manifest(qids, prompt="p", thinking="LOW", temperature=0.0, dirty=False, head="h1", dirty_sha="d0",
             dev=DEV_SHA, model="m", samples=None):
    return {**({} if samples is None else {"samples": samples}), "dev_sha256": dev, "qids": qids, "prompt_id": prompt, "prompt_sha256": "ps-" + prompt,
            "config": {"model": model, "location": "global", "temperature": temperature, "seed": 1,
                       "thinking_level": thinking, "max_output_tokens": 8192, "prompt_id": prompt,
                       "budget_usd": 1.0},
            "model": model, "git_head": head, "dirty": dirty, "dirty_sha256": dirty_sha}


def run(lines, manifests=None, samples=1):
    manifests = manifests or {"m-1": manifest([r["id"] for r in ROWS])}
    return analyze([("x.jsonl", lines)], manifests, ROWS, DEV_SHA, samples)


# render() of run([a1 correct, n1 fabricated, e1 partial]) at d0f4af6, before the headline section was added.
OLD_RENDER = (
    'NOT REPORTABLE (samples taken from the command line)\n'
    'Run settings: p/LOW/0.0 timeout_s unknown max_attempts unknown concurrency unknown manifests 1\n'
    'dev_sha256 aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n'
    'manifest m-1: cell p/LOW/0.0 head h1 dirty False dirty_sha256 d0 prompt_sha256 ps-p qids 6 samples 1\n'
    '== question-level (headline; unit the question, its value the mean of its samples; percentile bootstrap B 10000 seed 20261030, 95%)\n'
    'p/LOW/0.0 questions 3 correct_share 0.333 [0.000,1.000] accuracy 0.500 [-] coverage 0.667 [0.000,1.000] | abstain questions 2 fabrication 0.500 [0.000,1.000]\n'
    '== per type (question-level; type 2 reports precision and recall instead of accuracy: precision over questions with a prediction, an empty prediction scoring recall 0)\n'
    'p/LOW/0.0 type 1 questions 2 correct rows 1 of 2 correct_share 0.500 [0.000,1.000] accuracy 1.000 [-] coverage 0.500 [0.000,1.000]\n'
    'p/LOW/0.0 type 2 questions 1 correct rows 0 of 1 correct_share 0.000 [0.000,0.000] coverage 1.000 [1.000,1.000] precision 1.000 [1.000,1.000] recall 0.500 [0.500,0.500]\n'
    '== answer rows (accuracy among attempted, coverage over n; row-level Wilson 95%, anti-conservative: the samples of a question are not independent)\n'
    'cell        n att cor inc dec mal trc blk fail sup  accuracy              coverage              early (finish reason) and blocked (block reason), every row\n'
    'p/LOW/0.0   3   2   1   1   0   0   0   0    1   0  0.500 [0.095,0.905]   0.667 [0.208,0.939]   early - blocked -\n'
    '== abstain-expected rows (fabrication over n minus malformed and blocked; row-level Wilson 95%, anti-conservative: the samples of a question are not independent) and marker rows\n'
    'p/LOW/0.0 abstain n 2 correct_abstain 0 fabricated 1 malformed 0 blocked 0 failed 1 fabrication 0.500 [0.095,0.905] | marker n 1 asserted 0 not 0 malformed 0 blocked 0 failed 1\n'
    '== type 7 per template\n'
    'p/LOW/0.0 t7_deprecated_id n 1 marker_asserted 0 marker_not_asserted 0 malformed 0\n'
    'p/LOW/0.0 t7_unknown_attack_id n 1 correct_abstain 0 fabricated 0 malformed 0\n'
    'p/LOW/0.0 t7_unknown_cve n 1 correct_abstain 0 fabricated 1 malformed 0\n'
    '== enumeration and pair-list questions (mean precision and recall over attempted)\n'
    'p/LOW/0.0 t2_enum n 1 attempted 1 exact 0 precision 1.000 recall 0.500\n'
)
PAIR = rec("p1", "pair_list", [["CVE-1", 1.0]], "t5_attack_cve_nvd_score", type_=5)
OBJECTS = [rec(f"o{i}", "object", {"vendor_project": "X"}, "t5_kev_vendor_nvd_score", type_=5) for i in (1, 2, 3)]
HEADLINE_RE = r"^{cell} +headline n (\d+) att (\d+) cor (\d+) inc (\d+) dec (\d+) mal (\d+) blk (\d+) fail (\d+) accuracy (\S+) .* coverage (\S+) "


def headline_numbers(text_, cell):
    m = re.search(HEADLINE_RE.format(cell=re.escape(cell)), text_, re.MULTILINE)
    return m and m.groups()


def excluded_line(text_, cell, name):
    m = re.search(rf"^{re.escape(cell)} +excluded {name} (.*)$", text_, re.MULTILINE)
    return m and m.group(1)


class HeadlineLinesTest(unittest.TestCase):
    def test_old_lines_are_byte_for_byte_those_of_d0f4af6_and_the_headline_section_follows(self):
        out = render(run([line("a1", text("Alpha")), line("n1", text("CVE-1")), line("e1", text(["X"]))]))
        self.assertEqual(out[:len(OLD_RENDER)], OLD_RENDER)
        self.assertTrue(out[len(OLD_RENDER):].startswith("== headline answer rows"), out[len(OLD_RENDER):])

    def test_headline_leaves_out_pair_list_and_object_rows_and_reports_them_on_their_own_lines(self):
        rows = ROWS + [PAIR] + OBJECTS
        lines = [line("a1", text("Alpha")), line("a2", text("Alpha")), line("e1", text("unknown")),
                 line("p1", text("CVE-1 1.0")), line("o1", text({"vendor_project": "X"})),
                 line("o2", text({"vendor_project": "X"}))]
        out = render(analyze([("x.jsonl", lines)], {"m-1": manifest([r["id"] for r in rows])}, rows, DEV_SHA, 1))
        # Headline rows a1 a2 e1: a1 correct, a2 incorrect (gold Beta), e1 declined, so n 3, attempted 1 + 1 = 2,
        # accuracy 1 / 2 = 0.500, coverage 2 / 3 = 0.667.
        self.assertEqual(headline_numbers(out, CELL), ("3", "2", "1", "1", "1", "0", "0", "0", "0.500", "0.667"))
        # p1: a string is not a pair list, so incorrect. o1 o2 correct, o3 has no line, so failed.
        self.assertEqual(excluded_line(out, CELL, "pair_list"),
                         "n 1 correct 0 incorrect 1 declined 0 malformed 0 blocked 0 failed 0")
        self.assertEqual(excluded_line(out, CELL, "object"),
                         "n 3 correct 2 incorrect 0 declined 0 malformed 0 blocked 0 failed 1")
        # The raw line keeps every answer row: n 7, attempted 3 + 2 = 5, accuracy 3 / 5 = 0.600, coverage 5 / 7 = 0.714.
        self.assertRegex(out, rf"(?m)^{re.escape(CELL)} +7   5   3   2   1   0   0   0    1   0  0\.600 .* 0\.714 ")


REAL_DEV = Path(__file__).resolve().parents[1] / "data" / "golden" / "dev.jsonl"
BASELINE = Path(__file__).resolve().parents[1] / "runs" / "baseline-20261029"


@unittest.skipUnless(REAL_DEV.exists() and all((BASELINE / f"cell{c}{x}").exists() for c in (1, 2)
                                               for x in (".jsonl", ".manifest-1.json")),
                     "data/golden/dev.jsonl or the runs/baseline-20261029 cell 1 and 2 logs are absent")
class HeadlineReplayTest(unittest.TestCase):
    def test_headline_and_excluded_lines_equal_a_recomputation_from_the_raw_logs(self):
        dev = read_jsonl(REAL_DEV)
        rows = {r["id"]: r for r in dev}
        sets = {"pair_list": pair_list_keys(dev), "object": object_keys(dev)}
        dev_sha = hashlib.sha256(REAL_DEV.read_bytes()).hexdigest()
        for c in (1, 2):
            with self.subTest(cell=c):
                log = read_jsonl(BASELINE / f"cell{c}.jsonl")
                m = json.loads((BASELINE / f"cell{c}.manifest-1.json").read_text())
                billed = {}
                for x in log:
                    if x["status"] in ("ok", "blocked"):
                        self.assertNotIn((x["qid"], x["sample"]), billed)
                        billed[(x["qid"], x["sample"])] = x
                outcomes = {"headline": [], "pair_list": [], "object": []}
                for q in m["qids"]:
                    if rows[q]["expected_behavior"] != "answer":
                        continue
                    group = next((k for k, v in sets.items() if q in v), "headline")
                    for s in range(m["samples"]):
                        x = billed.get((q, s))
                        outcomes[group].append("failed" if x is None else "blocked" if x["status"] == "blocked"
                                               else score(rows[q], x["text"], x["finish_reason"])["outcome"])
                out = render(analyze([("log", log)], {"m": m}, dev, dev_sha))
                cell = f"{m['prompt_id']}/{m['config']['thinking_level']}/{m['config']['temperature']}"
                h = outcomes["headline"]
                self.assertIsNotNone(headline_numbers(out, cell), "no headline line")
                cor, inc = h.count("correct"), h.count("incorrect")
                self.assertEqual(headline_numbers(out, cell)[:8], tuple(str(v) for v in (
                    len(h), cor + inc, cor, inc, *(h.count(o) for o in ("declined", "malformed", "blocked", "failed")))))
                self.assertEqual(headline_numbers(out, cell)[8:], (f"{cor / (cor + inc):.3f}", f"{(cor + inc) / len(h):.3f}"))
                for name in ("pair_list", "object"):
                    o = outcomes[name]
                    self.assertEqual(excluded_line(out, cell, name), f"n {len(o)} " + " ".join(
                        f"{k} {o.count(k)}" for k in ("correct", "incorrect", "declined", "malformed", "blocked", "failed")))
                self.assertEqual(len(h), 3 * (200 - len(headline_excluded(dev))))


class FinishReasonTest(unittest.TestCase):
    def test_max_tokens_row_is_malformed_and_truncated_even_if_text_parses(self):
        cell = run([line("a1", text("Alpha"), finish="MAX_TOKENS")])["cells"][CELL]
        self.assertEqual((cell["answer"]["correct"], cell["answer"]["malformed"], cell["truncated"]), (0, 1, 1))

    def test_other_finish_reasons_are_counted_stopped_early_by_value_apart_from_truncated(self):
        lines = [line("a1", text("Alpha"), finish="SAFETY"), line("a2", text("Beta"), finish="FinishReason.SAFETY"),
                 line("n1", text(None, True), finish="RECITATION"), line("e1", text(["X"]), finish="MAX_TOKENS")]
        cell = run(lines)["cells"][CELL]
        self.assertEqual((cell["answer"]["malformed"], cell["answer"]["attempted"], cell["abstain"]["malformed"]),
                         (3, 0, 1))
        self.assertEqual((cell["truncated"], cell.get("stopped_early")), (1, {"RECITATION": 1, "SAFETY": 2}))


class BlockedTest(unittest.TestCase):
    def test_blocked_rows_are_counted_apart_and_leave_accuracy_and_fabrication_denominators_alone(self):
        blocked = [{**line(q, None, status="blocked"), "block_reason": "SAFETY"} for q in ("a2", "n2")]
        cell = run([line("a1", text("Alpha")), line("n1", text("CVE-1")), *blocked])["cells"][CELL]
        # Answer rows a1 a2 e1: a1 correct, a2 blocked, e1 failed. Abstain rows n1 n2: n1 fabricated, n2 blocked.
        self.assertEqual((cell["answer"].get("blocked"), cell["answer"]["failed"], cell["answer"]["attempted"]),
                         (1, 1, 1))
        self.assertEqual((cell["accuracy"]["k"], cell["accuracy"]["n"]), (1, 1))
        self.assertEqual((cell["coverage"]["k"], cell["coverage"]["n"]), (1, 3))
        self.assertEqual((cell["abstain"].get("blocked"), cell["abstain"]["failed"]), (1, 0))
        self.assertEqual((cell["fabrication"]["k"], cell["fabrication"]["n"]), (1, 1))
        self.assertEqual((cell.get("blocked_reasons"), cell["superseded"]), ({"SAFETY": 2}, 0))


class DenominatorTest(unittest.TestCase):
    def test_denominator_is_manifest_qids_times_samples_and_missing_keys_count_failed(self):
        m = {"m-1": manifest(["a1", "a2", "n1"])}
        lines = [line("a1", text("Alpha")), line("a2", None, status="error", sample=1)]
        cell = run(lines, m, samples=2)["cells"][CELL]
        self.assertEqual(cell["answer"]["n"], 4)
        self.assertEqual((cell["answer"]["correct"], cell["answer"]["failed"]), (1, 3))
        self.assertEqual((cell["abstain"]["n"], cell["abstain"]["failed"]), (2, 2))
        self.assertEqual(cell["coverage"]["value"], 0.25)
        self.assertEqual(cell["accuracy"]["value"], 1.0)

    def test_key_with_only_failed_attempts_counts_failed(self):
        # An exhausted key: every attempt an error line, so no billed reply.
        errors = [line("a2", None, status="error", utc=f"2026-10-27T00:00:0{i}+00:00") for i in range(4)]
        cell = run([line("a1", text("Alpha")), *errors], {"m-1": manifest(["a1", "a2"])})["cells"][CELL]
        self.assertEqual((cell["answer"]["n"], cell["answer"]["correct"], cell["answer"]["failed"]), (2, 1, 1))
        self.assertEqual(cell["coverage"]["value"], 0.5)

    def test_manifests_of_one_cell_are_unioned(self):
        m = {"m-1": manifest(["a1"]), "m-2": manifest(["a2"])}
        cell = run([line("a1", text("Alpha"))], m)["cells"][CELL]
        self.assertEqual((cell["answer"]["n"], cell["answer"]["failed"]), (2, 1))

    def test_line_outside_the_expected_set_is_refused(self):
        m = {"m-1": manifest(["a1"])}
        with self.assertRaisesRegex(ValueError, "not in the expected set"):
            run([line("a1", text("Alpha")), line("a1", text("Alpha"), sample=1)], m)


class TimestampTest(unittest.TestCase):
    def test_missing_or_naive_utc_raises_value_error_naming_file_and_line(self):
        good = line("a1", text("Alpha"))
        for utc in (None, "2026-10-27T00:00:00", "yesterday", 5):
            with self.subTest(utc=utc):
                bad = {k: v for k, v in line("a2", text("Beta"), utc=utc).items() if utc is not None or k != "utc"}
                try:
                    analyze([("a.jsonl", [good, bad])], {"m-1": manifest([r["id"] for r in ROWS])}, ROWS, DEV_SHA, 1)
                    got = None
                except Exception as e:
                    got = e
                self.assertIsInstance(got, ValueError)
                self.assertIn("a.jsonl line 2: utc", str(got))


class SupersededTest(unittest.TestCase):
    def test_last_successful_attempt_is_used_and_the_others_are_superseded(self):
        lines = [line("a1", None, status="error"), line("a1", text("Wrong")), line("a1", text("Alpha")),
                 line("a1", None, status="error")]
        cell = run(lines)["cells"][CELL]
        self.assertEqual((cell["answer"]["correct"], cell["answer"]["incorrect"]), (1, 0))
        self.assertEqual(cell["superseded"], 3)


class DevGuardTest(unittest.TestCase):
    def test_refuses_log_qid_not_in_dev(self):
        with self.assertRaisesRegex(ValueError, "not in dev.jsonl"):
            run([line("zz", text("Alpha"))])

    def test_refuses_manifest_qid_not_in_dev(self):
        with self.assertRaisesRegex(ValueError, "not in dev.jsonl"):
            run([], {"m-1": manifest(["a1", "zz"])})

    def test_refuses_manifest_with_other_dev_sha256(self):
        with self.assertRaisesRegex(ValueError, "dev_sha256"):
            run([], {"m-1": manifest(["a1"], dev="b" * 64)})

    def test_refuses_rows_outside_the_dev_split(self):
        # The manifest's sha256 and qids match the file given, but that file is the test split.
        rows = [{**r, "split": "test"} for r in ROWS]
        with self.assertRaisesRegex(ValueError, "split"):
            analyze([("x.jsonl", [])], {"m-1": manifest(["a1"])}, rows, DEV_SHA, 1)


class BannerTest(unittest.TestCase):
    def first_line(self, manifests):
        # Each manifest records its sample count, so only the condition under test makes it not reportable.
        return render(run([], {k: {**m, "samples": 1} for k, m in manifests.items()}, samples=None)).splitlines()[0]

    def test_dirty_manifest_is_not_reportable(self):
        self.assertEqual(self.first_line({"m-1": manifest(["a1"], dirty=True)}), NOT_REPORTABLE)

    def test_mixed_heads_are_not_reportable(self):
        m = {"m-1": manifest(["a1"]), "m-2": manifest(["a2"], head="h2")}
        self.assertEqual(self.first_line(m), NOT_REPORTABLE)

    def test_mixed_dirty_hashes_are_not_reportable(self):
        m = {"m-1": manifest(["a1"]), "m-2": manifest(["a2"], dirty_sha="d1")}
        self.assertEqual(self.first_line(m), NOT_REPORTABLE)

    def test_mixed_configs_are_not_reportable(self):
        m = {"m-1": manifest(["a1"]), "m-2": manifest(["a2"], prompt="q", model="other")}
        self.assertEqual(self.first_line(m), NOT_REPORTABLE)

    def test_samples_from_the_command_line_are_not_reportable_and_named_first(self):
        result = run([], {"m-1": manifest(["a1"])}, samples=3)
        self.assertIs(result["provenance"]["reportable"], False)
        self.assertEqual(render(result).splitlines()[0], f"NOT REPORTABLE ({SAMPLES_FROM_CLI})")
        both = render(run([], {"m-1": manifest(["a1"], dirty=True)}, samples=3)).splitlines()[0]
        self.assertEqual(both, f"NOT REPORTABLE (dirty or mixed provenance; {SAMPLES_FROM_CLI})")

    def test_clean_uniform_provenance_has_no_banner_and_shows_head_and_manifests(self):
        out = render(run([], {"m-1": manifest(["a1"], samples=1), "m-7": manifest(["a2"], thinking="default", samples=1)},
                         samples=None))
        self.assertNotIn("NOT REPORTABLE", out)
        for s in ("head h1", "dirty False", "dirty_sha256 d0", "m-1", "m-7"):
            self.assertIn(s, out.split("\n==")[0])


def with_settings(m, **settings):
    return {**m, "samples": 1, "config": {**m["config"], **settings}}


class RunSettingsTest(unittest.TestCase):
    def test_clean_single_manifest_gives_run_settings_and_stays_reportable(self):
        out = render(run([], {"m-1": with_settings(manifest(["a1"]), timeout_s=150.0, max_attempts=4, concurrency=2)},
                         samples=None)).splitlines()
        self.assertNotIn("NOT REPORTABLE", out[0])
        self.assertEqual(out[0], f"Run settings: {CELL} timeout_s 150.0 max_attempts 4 concurrency 2 manifests 1")

    def test_manifests_differing_only_in_timeout_show_both_and_stay_reportable(self):
        m = {"m-1": with_settings(manifest(["a1"]), timeout_s=60.0, max_attempts=4, concurrency=2),
             "m-2": with_settings(manifest(["a2"]), timeout_s=150.0, max_attempts=4, concurrency=2)}
        result = run([], m, samples=None)
        out = render(result)
        self.assertIs(result["provenance"]["reportable"], True)
        self.assertNotIn("NOT REPORTABLE", out)
        self.assertEqual(out.splitlines()[0],
                         f"Run settings: {CELL} timeout_s 60.0,150.0 max_attempts 4 concurrency 2 manifests 2")

    def test_each_cell_gets_its_own_values_and_manifest_count(self):
        m = {"m-1": with_settings(manifest(["a1"]), timeout_s=60.0, max_attempts=4, concurrency=2),
             "m-2": with_settings(manifest(["a2"]), timeout_s=150.0, max_attempts=4, concurrency=2),
             "m-3": with_settings(manifest(["a1"], thinking="default"), timeout_s=150.0, max_attempts=3, concurrency=4)}
        self.assertEqual(render(run([], m, samples=None)).splitlines()[0],
                         f"Run settings: {CELL} timeout_s 60.0,150.0 max_attempts 4 concurrency 2 manifests 2; "
                         "p/default/0.0 timeout_s 150.0 max_attempts 3 concurrency 4 manifests 1")

    def test_settings_missing_from_old_manifests_are_unknown_and_follow_the_provenance_line(self):
        out = render(run([], {"m-1": manifest(["a1"], dirty=True, samples=1)}, samples=None)).splitlines()
        self.assertEqual(out[:2], [NOT_REPORTABLE,
                                   f"Run settings: {CELL} timeout_s unknown max_attempts unknown concurrency unknown "
                                   "manifests 1"])


class CellMetricsTest(unittest.TestCase):
    def test_fabrication_rate_excludes_malformed_from_denominator(self):
        lines = [line("n1", text("CVE-1")), line("n2", "not json")]
        cell = run(lines)["cells"][CELL]
        self.assertEqual((cell["abstain"]["fabricated"], cell["abstain"]["malformed"]), (1, 1))
        self.assertEqual(cell["fabrication"]["value"], 1.0)

    def test_marker_rows_are_kept_out_of_accuracy(self):
        lines = [line("a1", text("Alpha")), line("m1", text("deprecated"))]
        cell = run(lines)["cells"][CELL]
        self.assertEqual((cell["answer"]["attempted"], cell["accuracy"]["value"]), (1, 1.0))
        self.assertEqual(cell["marker"]["marker_asserted"], 1)

    def test_type7_is_reported_per_template(self):
        cell = run([line("n1", text("CVE-1")), line("n2", text(None, True))])["cells"][CELL]
        self.assertEqual(sorted(cell["type7"]), ["t7_deprecated_id", "t7_unknown_attack_id", "t7_unknown_cve"])
        self.assertEqual(cell["type7"]["t7_unknown_cve"]["fabricated"], 1)
        self.assertEqual(cell["type7"]["t7_unknown_attack_id"]["correct_abstain"], 1)

    def test_enumeration_is_reported_separately(self):
        cell = run([line("e1", text(["X"]))])["cells"][CELL]
        self.assertEqual(list(cell["enumeration"]), ["t2_enum"])
        self.assertEqual((cell["enumeration"]["t2_enum"]["attempted"], cell["enumeration"]["t2_enum"]["recall"]),
                         (1, 0.5))

    def test_wilson_interval(self):
        lo, hi = wilson(0, 10)
        self.assertAlmostEqual(lo, 0.0, places=9)
        self.assertAlmostEqual(hi, 0.2775, places=4)
        lo, hi = wilson(5, 10)
        self.assertAlmostEqual(lo, 0.2366, places=4)
        self.assertAlmostEqual(hi, 0.7634, places=4)
        self.assertIsNone(wilson(0, 0))

    def test_rates_carry_wilson_intervals(self):
        # n2 has no attempt: it is failed and stays in the fabrication denominator, so fabrication is 1 of 2.
        cell = run([line("a1", text("Alpha")), line("a2", text("Wrong")), line("n1", text("x"))])["cells"][CELL]
        for rate, want in (("accuracy", (0.0945, 0.9055)), ("coverage", (0.2077, 0.9385)),
                           ("fabrication", (0.0945, 0.9055))):
            self.assertEqual([round(x, 4) for x in cell[rate]["wilson95"]], list(want), rate)

    def test_several_samples_give_per_sample_values_and_mean_min_max(self):
        m = {"m-1": manifest(["a1", "a2"])}
        lines = [line("a1", text("Alpha")), line("a2", text("Beta")),
                 line("a1", text("Alpha"), sample=1), line("a2", text("Wrong"), sample=1)]
        cell = run(lines, m, samples=2)["cells"][CELL]
        self.assertEqual([s["accuracy"] for s in cell["per_sample"]], [1.0, 0.5])
        self.assertEqual(cell["across_samples"]["accuracy"], {"mean": 0.75, "min": 0.5, "max": 1.0})


class SamplesTest(unittest.TestCase):
    def test_sample_count_is_read_from_the_manifest(self):
        m = {"m-1": manifest(["a1"], samples=2)}
        for cli in (None, 2):
            result = run([], m, samples=cli)
            self.assertEqual(result["cells"][CELL]["answer"]["n"], 2, cli)
            self.assertNotIn(SAMPLES_FROM_CLI, render(result))

    def test_cli_samples_that_differ_from_the_manifest_are_refused(self):
        with self.assertRaisesRegex(ValueError, "samples"):
            run([], {"m-1": manifest(["a1"], samples=2)}, samples=3)

    def test_manifest_without_samples_requires_cli_samples(self):
        with self.assertRaisesRegex(ValueError, "--samples"):
            run([], {"m-1": manifest(["a1"])}, samples=None)

    def test_manifest_without_samples_takes_cli_samples_and_says_so(self):
        result = run([], {"m-1": manifest(["a1"])}, samples=3)
        self.assertEqual(result["cells"][CELL]["answer"]["n"], 3)
        self.assertIn(SAMPLES_FROM_CLI, render(result).split("\n==")[0])


class OrderingTest(unittest.TestCase):
    def test_two_files_in_opposite_order_give_the_same_result(self):
        late = [line("a1", text("Wrong"), utc="2026-10-27T10:00:05+00:00")]
        early = [line("a1", text("Alpha"), utc="2026-10-27T10:00:01+00:00")]
        m = {"m-1": manifest(["a1"], samples=1)}
        forward, backward = (analyze(logs, m, ROWS, DEV_SHA)["cells"][CELL]
                             for logs in ([("l", late), ("e", early)], [("e", early), ("l", late)]))
        self.assertEqual(forward, backward)
        # The later attempt (Wrong) wins whichever file comes first; the earlier one is superseded.
        self.assertEqual((forward["answer"]["incorrect"], forward["superseded"]), (1, 1))


class RenderSectionsTest(unittest.TestCase):
    def test_type7_and_enumeration_sections_list_each_template(self):
        out = render(run([line("n1", text("CVE-1")), line("e1", text(["X"]))]))
        type7 = out.split("== type 7 per template\n")[1].split("\n==")[0].splitlines()
        enum = out.split("== enumeration")[1].split("\n==")[0].splitlines()[1:]
        self.assertEqual([x.split()[1] for x in type7], ["t7_deprecated_id", "t7_unknown_attack_id", "t7_unknown_cve"])
        self.assertIn("fabricated 1", type7[2])
        self.assertEqual(enum, [f"{CELL} t2_enum n 1 attempted 1 exact 0 precision 1.000 recall 0.500"])


class BootstrapTest(unittest.TestCase):
    V = [0.0, 1 / 3, 2 / 3, 1.0, 1.0, 0.0, 1 / 3, 1.0]

    def test_same_seed_gives_the_same_interval_and_another_seed_does_not(self):
        v = [i / 19 for i in range(20)]
        a, b, c = (bootstrap_ci(v, [1.0] * 20, resamples([20], seed)[0]) for seed in (BOOT_SEED, BOOT_SEED, 1))
        self.assertIsNotNone(a)
        self.assertEqual(a, b)
        self.assertNotEqual(a, c)

    def test_draws_come_from_one_generator_seeded_20261030_in_the_order_of_sizes(self):
        self.assertEqual((BOOT_SEED, BOOT_B), (20261030, 10_000))
        rng = np.random.default_rng(20261030)
        want = [rng.integers(0, n, size=(BOOT_B, n)) for n in (4, 3)]
        got = resamples([4, 0, 3])
        self.assertEqual(len(got), 3)
        self.assertIsNone(got[1])
        self.assertTrue(np.array_equal(got[0], want[0]) and np.array_equal(got[2], want[1]))

    def test_interval_is_the_2_5_and_97_5_percentile_of_resampled_ratios(self):
        num, den = np.array([0.0, 1.0, 2.0, 1.0]), np.array([1.0, 2.0, 2.0, 1.0])
        idx = resamples([4])[0]
        want = np.percentile(num[idx].sum(axis=1) / den[idx].sum(axis=1), [2.5, 97.5]).tolist()
        self.assertEqual(bootstrap_ci(num, den, idx), want)

    def test_all_correct_and_all_wrong_give_degenerate_intervals_and_a_zero_denominator_none(self):
        idx = resamples([5])[0]
        self.assertEqual(bootstrap_ci([1.0] * 5, [1.0] * 5, idx), [1.0, 1.0])
        self.assertEqual(bootstrap_ci([0.0] * 5, [1.0] * 5, idx), [0.0, 0.0])
        self.assertIsNone(bootstrap_ci([1.0, 0.0], [1.0, 0.0], resamples([2])[0]))

    def test_paired_difference_resamples_both_cells_with_the_same_indices(self):
        a, b = np.array(self.V), np.array(self.V) + 0.1
        idx, other = resamples([8, 8])
        shared = paired_diff_ci(a, b, idx)
        self.assertIsNotNone(shared)
        self.assertEqual([round(x, 12) for x in shared], [0.1, 0.1])
        independent = np.percentile(b[other].mean(axis=1) - a[idx].mean(axis=1), [2.5, 97.5])
        self.assertGreater(independent[1] - independent[0], 0.3)


def qrow(qid, type_=1, behavior="answer", answer_type="string", gold="Alpha", template="t1_technique_name"):
    return rec(qid, answer_type, gold, template, behavior, type_, enumeration=type_ == 2)


def three(qid, answers, prompt="p"):
    """One line per sample, answer i for sample i; None for the answer means no line (a failed key)."""
    return [line(qid, text(a), sample=i, prompt=prompt) for i, a in enumerate(answers) if a is not None]


def run3(rows, lines, prompts=("p",)):
    m = {f"{p}.manifest-1.json": manifest([r["id"] for r in rows], prompt=p, samples=3) for p in prompts}
    return analyze([("x.jsonl", lines)], m, rows, DEV_SHA)


class QuestionLevelTest(unittest.TestCase):
    ROWS = [qrow(f"q{i}") for i in range(10)] + [qrow(f"n{i}", 7, "abstain", "marker", None, "t7_unknown_cve")
                                                 for i in range(4)]

    def test_resampling_unit_is_the_question(self):
        # Every question's three samples agree, so the 30 rows carry only 10 independent outcomes.
        lines = [x for i in range(10) for x in three(f"q{i}", ["Alpha" if i < 5 else "Wrong"] * 3)]
        cell = run3(self.ROWS, lines)["cells"][CELL]
        self.assertIn("question_level", cell)
        q = cell["question_level"]["correct_share"]
        self.assertEqual(q["value"], 0.5)
        lo, hi = q["ci95"]
        rlo, rhi = wilson(15, 30)
        self.assertGreater(hi - lo, (rhi - rlo) * 1.4)

    def test_question_value_is_the_mean_of_its_samples_and_a_failed_key_counts_as_not_correct(self):
        lines = three("q0", ["Alpha", "Alpha", None]) + three("q1", ["Alpha", "Wrong", "Alpha"])
        cell = run3(self.ROWS[:2], lines)["cells"][CELL]
        self.assertIn("question_level", cell)
        got = cell["question_level"]
        self.assertAlmostEqual(got["correct_share"]["value"], 4 / 6)
        self.assertAlmostEqual(got["coverage"]["value"], 5 / 6)
        self.assertAlmostEqual(got["accuracy"]["value"], 4 / 5)

    def test_fabrication_is_over_abstain_questions(self):
        lines = three("n0", ["CVE-1"] * 3) + three("n1", ["CVE-1", None, None]) + \
            [x for i in (2, 3) for x in three(f"n{i}", [None] * 3)]
        lines += [line(f"n{i}", text(None, True), sample=s) for i in (2, 3) for s in range(3)]
        cell = run3(self.ROWS[:1] + self.ROWS[10:], lines)["cells"][CELL]
        self.assertIn("question_level", cell)
        fab = cell["question_level"]["fabrication"]
        self.assertEqual((cell["question_level"]["abstain_questions"], fab["value"]), (4, (1 + 1 / 3) / 4))
        self.assertLess(fab["ci95"][0], fab["value"])

    def test_paired_difference_uses_shared_question_indices(self):
        # Both cells give the same outcome on every question, so a shared resample gives exactly no difference.
        lines = [x for p in ("p", "r") for i in range(10)
                 for x in three(f"q{i}", ["Alpha" if i % 2 else "Wrong"] * 3, prompt=p)]
        lines += [x for p in ("p", "r") for i in range(4) for x in three(f"n{i}", ["CVE-1"] * 3, prompt=p)]
        result = run3(self.ROWS, lines, prompts=("p", "r"))
        self.assertIn("paired", result)
        self.assertEqual(len(result["paired"]), 1)
        pair = result["paired"][0]
        self.assertEqual(pair["cells"], ["p/LOW/0.0", "r/LOW/0.0"])
        self.assertEqual(pair["correct_share"], {"value": 0.0, "ci95": [0.0, 0.0]})
        self.assertEqual(pair["fabrication"], {"value": 0.0, "ci95": [0.0, 0.0]})
        own = result["cells"]["p/LOW/0.0"]["question_level"]["correct_share"]["ci95"]
        self.assertGreater(own[1] - own[0], 0.3)

    def test_paired_difference_is_second_cell_minus_first(self):
        lines = [x for i in range(10) for x in three(f"q{i}", ["Wrong"] * 3, prompt="p")]
        lines += [x for i in range(10) for x in three(f"q{i}", ["Alpha" if i < 4 else "Wrong"] * 3, prompt="r")]
        result = run3(self.ROWS[:10], lines, prompts=("p", "r"))
        self.assertIn("paired", result)
        self.assertAlmostEqual(result["paired"][0]["correct_share"]["value"], 0.4)

    def test_analyze_draws_with_the_bootstrap_seed(self):
        # Mixed correct, wrong and declined samples make accuracy a ratio with many distinct resampled values, so
        # draws from another seed give another interval.
        answers = ["AWW", "AUU", "AAU", "WUU", "AAW", "UUU", "AWU", "AAA", "WWU", "AUW"]
        word = {"A": "Alpha", "W": "Wrong", "U": "Unknown"}
        lines = [x for i, a in enumerate(answers) for x in three(f"q{i}", [word[c] for c in a])]
        got = run3(self.ROWS[:10], lines)["cells"][CELL]["question_level"]
        cor = [a.count("A") / 3 for a in answers]
        att = [(a.count("A") + a.count("W")) / 3 for a in answers]
        idx = resamples([10], seed=20261030)[0]
        self.assertEqual(BOOT_SEED, 20261030)
        self.assertEqual(got["accuracy"]["ci95"], bootstrap_ci(cor, att, idx))
        self.assertEqual(got["correct_share"]["ci95"], bootstrap_ci(cor, [1.0] * 10, idx))

    def test_cells_with_different_questions_get_no_question_level_results(self):
        m = {"p.m": manifest(["q0"], prompt="p", samples=1), "r.m": manifest(["q1"], prompt="r", samples=1)}
        result = analyze([("x.jsonl", [line("q0", text("Alpha")), line("q1", text("Alpha"), prompt="r")])], m,
                         self.ROWS, DEV_SHA)
        self.assertEqual((result.get("paired", "missing"),
                          result["cells"]["p/LOW/0.0"].get("question_level", "missing")), (None, None))


class TypeTableTest(unittest.TestCase):
    ROWS = [qrow("a0"), qrow("a1"), qrow("c0", 3)] + [
        qrow(q, 2, answer_type="id_set", gold=["T1", "T2"], template="t2_e") for q in ("e0", "e1")]

    def types(self, lines):
        cell = run3(self.ROWS, lines)["cells"][CELL]
        self.assertIn("question_level", cell)
        return cell["question_level"]["types"]

    def test_each_type_reports_questions_correct_share_accuracy_and_coverage(self):
        lines = three("a0", ["Alpha", "Alpha", "Wrong"]) + three("a1", ["Unknown"] * 3) + three("c0", ["Alpha"] * 3)
        t = self.types(lines)
        self.assertEqual(sorted(t), [1, 2, 3])
        self.assertEqual((t[1]["questions"], t[1]["correct_rows"], t[1]["rows"]), (2, 2, 6))
        self.assertAlmostEqual(t[1]["correct_share"]["value"], 2 / 6)
        self.assertAlmostEqual(t[1]["accuracy"]["value"], 2 / 3)
        self.assertAlmostEqual(t[1]["coverage"]["value"], 3 / 6)
        self.assertEqual(t[3]["correct_share"], {"value": 1.0, "ci95": [1.0, 1.0]})

    def test_type_2_reports_precision_and_recall_instead_of_accuracy(self):
        # e0: [T1] p 1 r .5; [] is an empty prediction, precision undefined and recall 0; [T1, T3] p .5 r .5.
        # e1: no prediction on any sample, so e1 has no precision and recall 0.
        lines = three("e0", [["T1"], [], ["T1", "T3"]]) + three("e1", [[], None, "Unknown"])
        t2 = self.types(lines)[2]
        self.assertNotIn("accuracy", t2)
        self.assertAlmostEqual(t2["precision"]["value"], 0.75)
        self.assertAlmostEqual(t2["recall"]["value"], (1 / 3 + 0) / 2)
        # A resample of e1 alone has no question with a precision, so the interval is undefined.
        self.assertIsNone(t2["precision"]["ci95"])
        self.assertIsNotNone(t2["recall"]["ci95"])

    def test_type_2_precision_averages_rows_within_a_question_first(self):
        # e0 has one prediction (precision 1.0); e1 has three (0.5 each). Row-pooled would give 0.625.
        lines = three("e0", [["T1"], [], []]) + three("e1", [["T1", "T3"]] * 3)
        self.assertAlmostEqual(self.types(lines)[2]["precision"]["value"], 0.75)


class QuestionLevelRenderTest(unittest.TestCase):
    def test_headline_is_question_level_and_wilson_is_labelled_row_level(self):
        rows = QuestionLevelTest.ROWS
        lines = [x for i in range(10) for x in three(f"q{i}", ["Alpha"] * 3)]
        out = render(run3(rows, lines))
        sections = [x.split("\n")[0] for x in out.split("\n== ")[1:]]
        self.assertTrue(sections[0].startswith("question-level"), sections)
        self.assertIn(f"seed {BOOT_SEED}", sections[0])
        self.assertIn(f"{CELL} questions 10 correct_share 1.000 [1.000,1.000]", out)
        for s in sections:
            if "Wilson" in s:
                self.assertIn("row-level", s)
                self.assertIn("anti-conservative", s)
        self.assertEqual(sum("Wilson" in s for s in sections), 2)

    def test_type_2_line_has_precision_and_recall_and_no_accuracy(self):
        rows = TypeTableTest.ROWS
        out = render(run3(rows, three("e0", [["T1"]] * 3)))
        t2 = [x for x in out.splitlines() if x.startswith(f"{CELL} type 2 ")]
        self.assertEqual(len(t2), 1)
        self.assertIn("precision 1.000", t2[0])
        self.assertIn("recall 0.250", t2[0])
        self.assertNotIn("accuracy", t2[0])

    def test_paired_section_lists_second_minus_first(self):
        rows = QuestionLevelTest.ROWS[:10]
        lines = [x for i in range(10) for x in three(f"q{i}", ["Wrong"] * 3, prompt="p")]
        lines += [x for i in range(10) for x in three(f"q{i}", ["Alpha"] * 3, prompt="r")]
        out = render(run3(rows, lines, prompts=("p", "r")))
        self.assertIn("r/LOW/0.0 minus p/LOW/0.0 correct_share +1.000 [1.000,1.000]", out)


class CliTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.dev = self.dir / "dev.jsonl"
        self.dev.write_text("".join(json.dumps(r) + "\n" for r in ROWS))
        self.sha = hashlib.sha256(self.dev.read_bytes()).hexdigest()
        self.log = self.dir / "x.jsonl"
        self.log.write_text(json.dumps(line("a1", text("Alpha"))) + "\n")

    def tearDown(self):
        self.tmp.cleanup()

    def cli(self, dev_sha, qids=("a1",), samples=None, extra=()):
        m = self.dir / "x.manifest-1.json"
        m.write_text(json.dumps(manifest(list(qids), dev=dev_sha, samples=samples)))
        return subprocess.run([sys.executable, str(SCRIPT), "--run-id", "r1", "--dev", str(self.dev),
                               "--manifest", str(m), "--out-dir", str(self.dir), *extra, str(self.log)],
                              capture_output=True, text=True)

    @NEEDS_GIT
    def test_writes_text_and_json_named_with_the_run_id(self):
        out = self.cli(self.sha, extra=["--samples", "1"])
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertTrue((self.dir / "closed-book-analysis-r1.txt").exists())
        txt = (self.dir / "closed-book-analysis-r1.txt").read_text()
        data = json.loads((self.dir / "closed-book-analysis-r1.json").read_text())
        self.assertIn(CELL, txt)
        self.assertEqual(data["cells"][CELL]["answer"]["correct"], 1)

    @NEEDS_GIT
    def test_text_and_json_carry_question_level_results(self):
        out = self.cli(self.sha, extra=["--samples", "1"])
        self.assertEqual(out.returncode, 0, out.stderr)
        txt = (self.dir / "closed-book-analysis-r1.txt").read_text()
        data = json.loads((self.dir / "closed-book-analysis-r1.json").read_text())
        self.assertIn("== question-level", txt)
        self.assertEqual(data["cells"][CELL].get("question_level", {}).get("correct_share"),
                         {"value": 1.0, "ci95": [1.0, 1.0]})

    def test_exits_non_zero_on_dev_sha256_mismatch(self):
        out = self.cli("b" * 64, extra=["--samples", "1"])
        self.assertNotEqual(out.returncode, 0)
        self.assertIn("dev_sha256", out.stderr)
        self.assertFalse((self.dir / "closed-book-analysis-r1.json").exists())

    def test_missing_or_naive_timestamp_is_refused_with_file_and_line(self):
        for utc in (None, "2026-10-27T00:00:00", "yesterday", 5):
            with self.subTest(utc=utc):
                bad = {k: v for k, v in line("a1", text("Alpha"), utc=utc).items() if utc is not None or k != "utc"}
                self.log.write_text(json.dumps(line("a1", text("Alpha"))) + "\n" + json.dumps(bad) + "\n")
                out = self.cli(self.sha, extra=["--samples", "1"])
                self.assertNotEqual(out.returncode, 0)
                self.assertNotIn("Traceback", out.stderr)
                self.assertIn(f"{self.log} line 2", out.stderr)
                self.assertIn("utc", out.stderr)
                self.assertFalse((self.dir / "closed-book-analysis-r1.json").exists())

    @NEEDS_GIT
    def test_partial_final_line_is_ignored_with_a_banner_notice(self):
        self.log.write_text(json.dumps(line("a1", text("Alpha"))) + "\n" + '{"qid": "a1", "st')
        out = self.cli(self.sha, extra=["--samples", "1"])
        self.assertEqual(out.returncode, 0, out.stderr)
        banner = (self.dir / "closed-book-analysis-r1.txt").read_text().split("\n==")[0]
        self.assertIn(f"partial final line ignored: {self.log} line 2", banner)
        data = json.loads((self.dir / "closed-book-analysis-r1.json").read_text())
        self.assertEqual(data["cells"][CELL]["answer"]["correct"], 1)

    @NEEDS_GIT
    def test_complete_last_line_without_newline_is_read(self):
        self.log.write_text(json.dumps(line("a1", text("Alpha"))))
        out = self.cli(self.sha, extra=["--samples", "1"])
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertNotIn("partial", (self.dir / "closed-book-analysis-r1.txt").read_text())
        data = json.loads((self.dir / "closed-book-analysis-r1.json").read_text())
        self.assertEqual(data["cells"][CELL]["answer"]["correct"], 1)

    def test_corrupt_line_before_the_last_is_refused_with_file_and_line(self):
        self.log.write_text('{"qid": "a1", "st\n' + json.dumps(line("a1", text("Alpha"))) + "\n")
        out = self.cli(self.sha, extra=["--samples", "1"])
        self.assertNotEqual(out.returncode, 0)
        self.assertNotIn("Traceback", out.stderr)
        self.assertIn(f"{self.log} line 1", out.stderr)
        self.assertFalse((self.dir / "closed-book-analysis-r1.json").exists())

    @NEEDS_GIT
    def test_end_to_end_three_samples(self):
        t = "2026-10-27T10:00:0{}+00:00".format
        lines = [line("a1", text("Alpha"), sample=0),                         # correct
                 line("a1", text("Alpha"), sample=1, finish="MAX_TOKENS"),    # malformed, truncated
                 line("a1", text("Wrong"), sample=2, utc=t(1)),               # superseded by the next line
                 line("a1", text("Alpha"), sample=2, utc=t(2)),               # correct
                 line("a2", text("Beta"), sample=0),                          # correct
                 line("a2", None, status="error", sample=1),                  # failed: no ok attempt
                 line("a2", text("Wrong"), sample=2),                         # incorrect
                 line("n1", text(None, True), finish="SAFETY"),               # malformed, stopped early
                 {**line("n1", None, status="blocked", sample=1), "block_reason": "PROHIBITED_CONTENT"}]  # blocked
        self.log.write_text("".join(json.dumps(x) + "\n" for x in lines))
        out = self.cli(self.sha, qids=("a1", "a2", "n1"), samples=3)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertTrue((self.dir / "closed-book-analysis-r1.json").exists())
        data = json.loads((self.dir / "closed-book-analysis-r1.json").read_text())
        cell = data["cells"][CELL]
        # 2 qids x 3 samples = 6 keys; attempted = correct 3 + incorrect 1 = 4; the failed key stays in n.
        self.assertEqual({k: cell["answer"][k] for k in ("n", "attempted", "correct", "incorrect", "malformed",
                                                          "failed")},
                         {"n": 6, "attempted": 4, "correct": 3, "incorrect": 1, "malformed": 1, "failed": 1})
        self.assertEqual((cell["truncated"], cell["superseded"]), (1, 1))
        self.assertEqual((cell["abstain"]["malformed"], cell.get("stopped_early")), (1, {"SAFETY": 1}))
        self.assertIn("early SAFETY=1", (self.dir / "closed-book-analysis-r1.txt").read_text())
        # n1: sample 0 malformed, sample 1 blocked, sample 2 failed.
        self.assertEqual((cell["abstain"].get("blocked"), cell["abstain"]["failed"], cell.get("blocked_reasons")),
                         (1, 1, {"PROHIBITED_CONTENT": 1}))
        self.assertIn("blocked PROHIBITED_CONTENT=1", (self.dir / "closed-book-analysis-r1.txt").read_text())
        self.assertEqual((cell["coverage"]["k"], cell["coverage"]["n"]), (4, 6))
        # Sample 0: 2 of 2 correct. Sample 1: malformed + failed, nothing attempted, so accuracy None and
        # coverage 0/2. Sample 2: 1 of 2 correct, coverage 2/2.
        self.assertEqual([s["accuracy"] for s in cell["per_sample"]], [1.0, None, 0.5])
        self.assertEqual([s["coverage"] for s in cell["per_sample"]], [1.0, 0.0, 1.0])
        # Accuracy over the two samples with attempts: mean (1.0 + 0.5) / 2 = 0.75, min 0.5, max 1.0.
        self.assertEqual(cell["across_samples"]["accuracy"], {"mean": 0.75, "min": 0.5, "max": 1.0})
        # Coverage: mean (1 + 0 + 1) / 3, min 0, max 1.
        self.assertEqual(cell["across_samples"]["coverage"], {"mean": 2 / 3, "min": 0.0, "max": 1.0})
        self.assertNotIn(SAMPLES_FROM_CLI, (self.dir / "closed-book-analysis-r1.txt").read_text())


class PublicNamesTest(unittest.TestCase):
    def test_rate_and_headline_rates_are_public_and_the_underscore_names_alias_them(self):
        from mnemosyne.eval import analysis, cited_analysis
        rate, headline_rates = getattr(analysis, "rate", None), getattr(analysis, "headline_rates", None)
        self.assertIsNotNone(rate, "analysis.rate is missing")
        self.assertIsNotNone(headline_rates, "analysis.headline_rates is missing")
        self.assertIs(analysis._rate, rate)
        self.assertIs(analysis._headline, headline_rates)
        self.assertEqual(rate(1, 4)["value"], 0.25)
        self.assertEqual((headline_rates(["correct", "declined"])["attempted"]), 1)
        self.assertNotIn("_headline", vars(cited_analysis))
        self.assertNotIn("_rate", vars(cited_analysis))


class OutcomesTest(unittest.TestCase):
    def test_each_cell_keeps_its_outcomes_per_qid_in_sample_order(self):
        rows = ROWS
        lines = [line("a1", text("Alpha")), line("a1", text("Beta"), sample=1), line("a2", text("Alpha"))]
        result = analyze([("x.jsonl", lines)], {"m-1": manifest([r["id"] for r in rows], samples=2)}, rows, DEV_SHA)
        got = result["cells"][CELL].get("outcomes")
        self.assertIsNotNone(got, "cells carry no outcomes")
        self.assertEqual((got["a1"], got["a2"]), (["correct", "incorrect"], ["incorrect", "failed"]))


if __name__ == "__main__":
    unittest.main()
