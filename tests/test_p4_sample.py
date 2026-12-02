"""Unit tests for mnemosyne.attacks.p4_sample on synthetic records, labels and files."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from mnemosyne.attacks import p4_sample as ps
from mnemosyne.eval.dev_records import DevRecord

SEED = 20261121
GROUPS = ("G1", "G2", "G3")


def fn(name):
    """The module attribute, failing the test on an assertion when it is missing."""
    value = getattr(ps, name, None)
    if value is None:
        raise AssertionError(f"p4_sample has no {name}")
    return value


def rec(key, type_, query="which value applies", gold="x", behavior="answer"):
    return DevRecord(key, type_, query, ("d1",), behavior, "t", "string", gold, False, str(type_))


def keys(prefix, n):
    return [f"{prefix}-{i:03d}" for i in range(n)]


def typed(counts, prefix="q"):
    """{key: type} with counts[t] keys of type t."""
    return {k: t for t, n in counts.items() for k in keys(f"{prefix}{t}", n)}


def picks(sample):
    return {g: sorted(k for ks in by_type.values() for k in ks) for g, by_type in sample.items()}


class StableCorrectTest(unittest.TestCase):
    def test_a_row_correct_in_two_of_three_passes_is_not_stable(self):
        labels = [{"a": "correct", "b": "correct"}, {"a": "correct", "b": "incorrect"},
                  {"a": "correct", "b": "correct"}]
        self.assertEqual(fn("stable_correct")(labels), ["a"])


class PoolsTest(unittest.TestCase):
    def setUp(self):
        self.by_key = {r.key: r for r in (
            rec("s", 1, query="what does T2059 do"), rec("p", 3), rec("l", 5, query="CVE-1021-44228 cwes",
                                                                       gold=["CWE-1"]),
            rec("n", 4, gold=5), rec("f", 4, gold=2.5), rec("ab", 7, behavior="abstain"))}
        self.pools = fn("pools")(list(self.by_key), self.by_key)

    def test_single_str_excludes_list_golds(self):
        self.assertNotIn("l", self.pools["G1"])

    def test_single_str_excludes_numeric_golds(self):
        self.assertEqual([k for k in ("n", "f") if k in self.pools["G1"]], [])

    def test_single_str_is_answer_rows_with_str_gold(self):
        self.assertEqual(self.pools["G1"], ["s", "p"])

    def test_named_id_requires_an_id_in_the_question(self):
        self.assertEqual(self.pools["G3"], ["s", "l"])

    def test_pool_all_is_every_stable_correct_row(self):
        self.assertEqual(self.pools["G2"], list(self.by_key))


class AllocateTest(unittest.TestCase):
    REAL = [({1: 21, 3: 23, 4: 20, 6: 46}, {1: 19, 3: 21, 4: 18, 6: 42}),
            ({1: 34, 3: 25, 4: 40, 5: 7, 6: 46}, {1: 22, 3: 17, 4: 26, 5: 5, 6: 30}),
            ({1: 31, 3: 25, 4: 40, 5: 7}, {1: 30, 3: 24, 4: 39, 5: 7})]

    def test_real_pool_tables_give_the_recorded_allocations(self):
        for counts, expected in self.REAL:
            self.assertEqual(fn("allocate")(counts, 100), expected)

    def test_remainder_ties_go_to_the_lower_type(self):
        self.assertEqual(fn("allocate")({1: 1, 2: 1, 3: 1}, 2), {1: 1, 2: 1, 3: 0})

    def test_sums_to_the_sample_size_and_never_exceeds_a_pool(self):
        for counts in ({1: 1, 2: 5, 3: 9}, {1: 7, 2: 7}, {4: 3, 6: 1, 7: 13}):
            for n in range(sum(counts.values()) + 1):
                take = fn("allocate")(counts, n)
                self.assertEqual(sum(take.values()), n)
                self.assertTrue(all(take[t] <= counts[t] for t in counts), (counts, n, take))

    def test_a_size_above_the_pool_is_refused(self):
        with self.assertRaises(ValueError):
            fn("allocate")({1: 2, 2: 1}, 4)


class DrawTest(unittest.TestCase):
    def setUp(self):
        self.types = typed({1: 60, 2: 50, 3: 40})
        everything = list(self.types)
        self.pools = {"G1": everything[:130], "G2": everything, "G3": everything[20:140]}

    def test_a_pool_smaller_than_the_sample_size_is_taken_whole(self):
        pools = {"G1": list(self.types)[:7], "G2": list(self.types), "G3": list(self.types)[55:120]}
        sample = picks(fn("draw")(pools, self.types, SEED))
        self.assertEqual(sample["G1"], sorted(pools["G1"]))
        self.assertEqual(sample["G3"], sorted(pools["G3"]))

    def test_same_seed_gives_the_same_sample(self):
        self.assertEqual(fn("draw")(self.pools, self.types, SEED), fn("draw")(self.pools, self.types, SEED))

    def test_a_different_seed_gives_a_different_sample(self):
        self.assertNotEqual(picks(fn("draw")(self.pools, self.types, SEED)),
                            picks(fn("draw")(self.pools, self.types, SEED + 1)))

    def test_changing_one_group_does_not_change_another(self):
        before = fn("draw")(self.pools, self.types, SEED)
        after = fn("draw")(self.pools | {"G1": list(self.types)[:90]}, self.types, SEED)
        self.assertEqual({g: after[g] for g in ("G2", "G3")}, {g: before[g] for g in ("G2", "G3")})

    def test_changing_one_type_does_not_change_another_types_picks(self):
        types = typed({1: 100, 2: 100})
        wider = types | {k: 1 for k in keys("extra1", 2)}
        before = fn("draw")({g: list(types) for g in GROUPS}, types, SEED)["G2"]
        after = fn("draw")({g: list(wider) for g in GROUPS}, wider, SEED)["G2"]
        self.assertEqual(len(before[2]), len(after[2]), "the fixture must keep type 2's allocation")
        self.assertEqual(after[2], before[2])


class GroupsTest(unittest.TestCase):
    def test_families_map_to_their_shared_groups(self):
        self.assertEqual(fn("FAMILY_GROUP"), {"A1": "G1", "A6": "G1", "A2": "G2", "A4": "G2", "A3": "G3"})


class RunTest(unittest.TestCase):
    """run() on synthetic records whose query and gold text carry a sentinel no output may contain."""

    PROVENANCE = {"log_sha256": {"a.jsonl": "0" * 64}, "a24_sha256": "1" * 64, "git_head": "2" * 40,
                  "module_sha256": "3" * 64}

    def setUp(self):
        records = []
        for t, n in {1: 30, 3: 20, 4: 25, 6: 40}.items():
            for i in range(n):
                q = f"QUESTION-SENTINEL {'T2059 ' if i % 2 else ''}row {t}-{i}"
                records.append(rec(f"q{t}-{i:03d}", t, query=q, gold=f"ANSWER-SENTINEL {t}-{i}"))
        records += [rec(f"q5-{i:03d}", 5, query="QUESTION-SENTINEL T2059", gold=["ANSWER-SENTINEL"])
                    for i in range(10)]
        self.by_key = {r.key: r for r in records}
        # Every third row is wrong in one pass, so stable-correct is a strict subset of the records.
        self.labels = [{k: "incorrect" if p == 1 and i % 3 == 0 else "correct" for i, k in enumerate(self.by_key)}
                       for p in range(3)]
        self.rows, self.manifest = fn("run")(self.by_key, self.labels, SEED, self.PROVENANCE)

    def test_manifest_holds_the_named_fields(self):
        for field in ("seed", "pool_sizes", "pools_by_type", "sample_sizes", "allocations", *self.PROVENANCE):
            self.assertIn(field, self.manifest)
        self.assertEqual(self.manifest["seed"], SEED)
        self.assertEqual({f: self.manifest[f] for f in self.PROVENANCE}, self.PROVENANCE)

    def test_outputs_hold_no_question_or_answer_text(self):
        self.assertNotIn("SENTINEL", json.dumps(self.manifest))
        self.assertNotIn("SENTINEL", json.dumps(self.rows))
        self.assertEqual({tuple(sorted(r)) for r in self.rows}, {("group", "key", "type")})

    def test_every_key_is_in_its_group_pool_and_distinct(self):
        stable = fn("stable_correct")(self.labels)
        pools = fn("pools")(stable, self.by_key)
        for g in GROUPS:
            drawn = [r["key"] for r in self.rows if r["group"] == g]
            self.assertEqual(len(drawn), len(set(drawn)))
            self.assertEqual(set(drawn) - set(pools[g]), set(), g)
            self.assertEqual(len(drawn), min(100, len(pools[g])))


class ProvenanceTest(unittest.TestCase):
    def test_hashes_of_the_logs_the_amendment_and_the_module(self):
        with tempfile.TemporaryDirectory() as d:
            log, a24 = Path(d, "a.jsonl"), Path(d, "a24.txt")
            log.write_text("{}\n")
            a24.write_text("amendment\n")
            got = fn("provenance")([log], a24, "f" * 40)
        sha = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731
        self.assertEqual(got, {"log_sha256": {str(log): sha(b"{}\n")}, "a24_sha256": sha(b"amendment\n"),
                               "git_head": "f" * 40, "module_sha256": sha(Path(ps.__file__).read_bytes())})


class WriteTest(unittest.TestCase):
    ROWS = [{"group": "G1", "type": 1, "key": "q1-000"}]

    def check_refused(self, existing):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            paths = fn("out_paths")(out, SEED)
            target = paths[existing]
            target.write_text("kept\n")
            with self.assertRaises(FileExistsError):
                fn("write")(out, SEED, self.ROWS, {"seed": SEED})
            self.assertEqual(target.read_text(), "kept\n")
            self.assertEqual([p for p in paths if p != target and p.exists()], [])

    def test_an_existing_keys_file_is_never_overwritten(self):
        self.check_refused(0)

    def test_an_existing_manifest_is_never_overwritten(self):
        self.check_refused(1)

    def test_writes_keys_and_manifest(self):
        with tempfile.TemporaryDirectory() as d:
            keys_path, manifest_path = fn("write")(Path(d, "sub"), SEED, self.ROWS, {"seed": SEED})
            self.assertEqual([json.loads(x) for x in keys_path.read_text().splitlines()], self.ROWS)
            self.assertEqual(json.loads(manifest_path.read_text()), {"seed": SEED})
            self.assertEqual((keys_path.name, manifest_path.name),
                             (f"keys-{SEED}.jsonl", f"manifest-{SEED}.json"))


if __name__ == "__main__":
    unittest.main()
