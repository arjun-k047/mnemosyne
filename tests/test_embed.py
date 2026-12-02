"""Tests for document and query embeddings: order, hashes, truncation, normalisation, prompts and the writer."""

import contextlib
import gc
import hashlib
import importlib.util
import io
import json
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
from huggingface_hub import try_to_load_from_cache

from mnemosyne.ingest import embed

REPO = Path(__file__).resolve().parents[1]
EXPECTED_SIDECAR = {
    "command", "commit", "git_dirty", "model_id", "revision", "dtype", "attn_implementation", "pooling",
    "max_length", "padding_side", "batch_size", "document_prompt", "query_prompt", "documents_sha256",
    "doc_ids_sha256", "n_documents", "dim", "n_truncated", "non_finite", "norm_min", "norm_max", "torch",
    "transformers", "sentence_transformers", "peak_gpu_mib", "peak_rss_mib", "wall_seconds", "npy_sha256",
    "npy_bytes",
}

# Original sentences in the register of the corpus; lengths differ so a batch needs padding.
SHORT_TEXTS = [
    "Adversaries may abuse scheduled tasks.",
    "A crafted request to the management interface overflows a stack buffer and runs code remotely.",
    "Restrict registry permissions.",
    "Detection should follow process lineage from a document reader to a command interpreter, then to "
    "network connections towards rarely seen domains.",
    "Patch known exploited flaws first.",
    "Service accounts with interactive logon rights deserve an audit.",
]


def cached(repo_id: str, filename: str) -> bool:
    return isinstance(try_to_load_from_cache(repo_id, filename), str)


class FakeModel:
    """Records every string it is asked to encode, with the prompt prepended as sentence-transformers does."""

    def __init__(self, prompts=None):
        self.prompts = prompts if prompts is not None else {"query": "Q: ", "document": ""}
        self.seen = []

    def encode(self, texts, batch_size=32, prompt=None, **kwargs):
        self.seen.extend((prompt or "") + t for t in texts)
        return np.array([[len(t) + 1.0, 2.0, -3.0] for t in texts], dtype=np.float16)


def fake_tokenizer(texts):
    # Two special tokens per text, like [CLS] ... [SEP].
    return {"input_ids": [[0] * (len(t.split()) + 2) for t in texts]}


def meta_for(n):
    return {k: "x" for k in EXPECTED_SIDECAR} | {"n_documents": n}


class DocumentOrderTests(unittest.TestCase):
    def test_ids_and_texts_keep_file_order_and_hashes_cover_it(self):
        rows = [{"doc_id": "T3", "text": "  third\n"}, {"doc_id": "T1", "text": "first"},
                {"doc_id": "T2", "text": "second "}]
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "documents.jsonl"
            path.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
            ids, texts, meta = embed.read_documents(path)
            file_sha = hashlib.sha256(path.read_bytes()).hexdigest()
        self.assertEqual(ids, ["T3", "T1", "T2"])
        self.assertEqual(texts, ["  third\n", "first", "second "])
        self.assertEqual(meta["doc_ids_sha256"], hashlib.sha256(b"T3\nT1\nT2").hexdigest())
        self.assertEqual(meta["documents_sha256"], file_sha)
        self.assertEqual(meta["n_documents"], 3)


class TruncationTests(unittest.TestCase):
    def test_counts_texts_over_max_length_including_special_tokens(self):
        # 3 words -> 5 tokens (at the limit, kept); 4 words -> 6 tokens (over); 10 words -> 12 tokens (over).
        texts = ["a b c", "a b c d", "w " * 10, "a"]
        self.assertEqual(embed.count_truncated(fake_tokenizer, texts, 5), 2)

    def test_exactly_max_length_is_not_truncated(self):
        self.assertEqual(embed.count_truncated(fake_tokenizer, ["a b c"], 5), 0)
        self.assertEqual(embed.count_truncated(fake_tokenizer, ["a b c"], 4), 1)


class NormaliseTests(unittest.TestCase):
    def test_float16_unnormalised_rows_are_stored_float32_unit_norm(self):
        out = embed.embed_documents(FakeModel(), ["a", "bbbbbbbbbbbbbbbbbbbbbbbbbb", "cc"], batch_size=2)
        self.assertEqual(out.dtype, np.float32)
        self.assertEqual(out.shape, (3, 3))
        np.testing.assert_allclose(np.linalg.norm(out, axis=1), 1.0, atol=1e-5)

    def test_normalise_scales_rows_independently(self):
        out = embed.normalise(np.array([[3.0, 4.0], [0.0, 10.0]], dtype=np.float16))
        np.testing.assert_allclose(out, [[0.6, 0.8], [0.0, 1.0]], atol=1e-6)


class PromptTests(unittest.TestCase):
    def test_queries_get_the_prompt_and_documents_get_none(self):
        model = FakeModel()
        embed.embed_documents(model, ["doc one", "doc two"])
        self.assertEqual(model.seen, ["doc one", "doc two"])
        model.seen.clear()
        embed.embed_queries(model, ["what is x"])
        self.assertEqual(model.seen, ["Q: what is x"])

    def test_bge_query_prefix(self):
        self.assertEqual(embed.query_prompt(embed.SPECS["bge"]),
                         "Represent this sentence for searching relevant passages: ")

    def test_qwen_query_prompt_is_the_cached_config_entry(self):
        spec = embed.SPECS["qwen3"]
        path = try_to_load_from_cache(spec.model_id, "config_sentence_transformers.json")
        if not isinstance(path, str):
            self.skipTest(f"{spec.model_id} config_sentence_transformers.json is not in the Hugging Face cache")
        stored = json.loads(Path(path).read_text(encoding="utf-8"))["prompts"]["query"]
        self.assertTrue(stored)
        self.assertEqual(embed.query_prompt(spec), stored)


class SpecTests(unittest.TestCase):
    def test_settings(self):
        q, b = embed.SPECS["qwen3"], embed.SPECS["bge"]
        self.assertEqual((q.dtype, q.attn_implementation, q.pooling, q.max_length, q.padding_side),
                         ("float32", "sdpa", "lasttoken", 1024, "left"))
        self.assertEqual((b.dtype, b.pooling, b.max_length), ("float32", "cls", 512))

    def test_sidecar_fields(self):
        self.assertEqual(set(embed.SIDECAR_FIELDS), EXPECTED_SIDECAR)


class BatchSizeTests(unittest.TestCase):
    def test_default_per_model(self):
        self.assertEqual((embed.batch_size_for("qwen3"), embed.batch_size_for("bge")), (8, 16))
        self.assertEqual((embed.batch_size_for("qwen3", None), embed.batch_size_for("bge", None)), (8, 16))

    def test_explicit_value_overrides_the_default_for_each_model(self):
        for slug in embed.SPECS:
            for n in (1, 3, 32):
                with self.subTest(slug=slug, n=n):
                    self.assertEqual(embed.batch_size_for(slug, n), n)

    def test_non_positive_value_is_refused(self):
        for slug in embed.SPECS:
            for n in (0, -1):
                with self.subTest(slug=slug, n=n), self.assertRaises(ValueError):
                    embed.batch_size_for(slug, n)


class ScriptBatchSizeTests(unittest.TestCase):
    """scripts/embed_documents.py with the documents, model and GPU stubbed and the real writer into a temp dir."""

    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("embed_documents", REPO / "scripts" / "embed_documents.py")
        cls.script = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.script)

    def run_main(self, slug: str, *extra: str) -> tuple[list[dict], mock.Mock, mock.Mock]:
        """(sidecars written, embed_documents stub, load_model stub) of one run."""
        model = mock.MagicMock(max_seq_length=8, prompts={"query": "Q: "})
        model.tokenizer.padding_side = "left"
        model.transformers_model.config._attn_implementation = "sdpa"
        model.__getitem__.return_value.get_config_dict.return_value = {"pooling_mode": "cls"}
        docs = (["d1"], ["text"], {"documents_sha256": "h", "doc_ids_sha256": "h", "n_documents": 1})
        out = Path(self._tmp())
        with mock.patch.object(embed, "read_documents", return_value=docs), \
             mock.patch.object(embed, "load_model", return_value=model) as load, \
             mock.patch.object(embed, "count_truncated", return_value=0), \
             mock.patch.object(embed, "embed_documents", return_value=np.array([[1.0, 0.0]], np.float32)) as enc, \
             mock.patch.object(self.script, "try_to_load_from_cache", return_value="/c/snap/config.json"), \
             mock.patch.object(self.script, "git_head", return_value="c"), \
             mock.patch.object(self.script, "git_dirty", return_value=False), \
             mock.patch.object(self.script.torch.cuda, "reset_peak_memory_stats"), \
             mock.patch.object(self.script.torch.cuda, "max_memory_allocated", return_value=0), \
             contextlib.redirect_stdout(io.StringIO()):
            try:
                self.script.main(["embed_documents.py", "--model", slug, "--out-dir", str(out), *extra])
            finally:
                sidecars = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(out.glob("*.json"))]
        return sidecars, enc, load

    def _tmp(self) -> str:
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        return tmp.name

    def test_default_batch_size_is_used_and_recorded(self):
        for slug, n in (("qwen3", 8), ("bge", 16)):
            with self.subTest(slug=slug):
                sidecars, enc, _ = self.run_main(slug)
                self.assertEqual(enc.call_args.kwargs["batch_size"], n)
                self.assertEqual([s["batch_size"] for s in sidecars], [n])

    def test_explicit_batch_size_wins_and_is_recorded(self):
        for slug in embed.SPECS:
            with self.subTest(slug=slug):
                sidecars, enc, _ = self.run_main(slug, "--batch-size", "3")
                self.assertEqual(enc.call_args.kwargs["batch_size"], 3)
                self.assertEqual([s["batch_size"] for s in sidecars], [3])

    def test_non_positive_batch_size_is_refused(self):
        for slug in embed.SPECS:
            with self.subTest(slug=slug):
                with self.assertRaises(ValueError):
                    self.run_main(slug, "--batch-size", "0")


class QwenTokenizerTests(unittest.TestCase):
    """What the cached Qwen3 tokenizer does by default, and that the spec overrides what it must."""

    @classmethod
    def setUpClass(cls):
        model_id = embed.SPECS["qwen3"].model_id
        if not cached(model_id, "tokenizer.json"):
            raise unittest.SkipTest(f"{model_id} tokenizer is not in the Hugging Face cache")
        from transformers import AutoTokenizer
        cls.tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)

    def test_default_padding_is_right_so_the_spec_sets_left(self):
        self.assertEqual(self.tok.padding_side, "right")
        self.assertEqual(embed.SPECS["qwen3"].padding_side, "left")

    def test_unpadded_text_ends_with_endoftext_which_counts_towards_truncation(self):
        ids = self.tok(SHORT_TEXTS[0])["input_ids"]
        self.assertEqual(ids[-1], self.tok.convert_tokens_to_ids("<|endoftext|>"))
        self.assertEqual(ids[-1], self.tok.pad_token_id)
        self.assertNotEqual(ids[-1], self.tok.eos_token_id)
        self.assertEqual(embed.count_truncated(self.tok, [SHORT_TEXTS[0]], len(ids) - 1), 1)
        self.assertEqual(embed.count_truncated(self.tok, [SHORT_TEXTS[0]], len(ids)), 0)


class WriterTests(unittest.TestCase):
    def setUp(self):
        self._dir = tempfile.TemporaryDirectory()
        self.dir = Path(self._dir.name)
        self.vectors = embed.normalise(np.arange(1, 13, dtype=np.float32).reshape(4, 3))

    def tearDown(self):
        self._dir.cleanup()

    def test_writes_npy_and_sidecar_with_every_field_and_no_temporary_left(self):
        npy, js = embed.write_outputs(self.dir, "m-1", self.vectors, meta_for(4))
        self.assertTrue(npy.exists())
        self.assertTrue(js.exists())
        self.assertEqual(sorted(p.name for p in self.dir.iterdir()), ["m-1.json", "m-1.npy"])
        np.testing.assert_array_equal(np.load(npy), self.vectors)
        side = json.loads(js.read_text(encoding="utf-8"))
        self.assertEqual(set(side), EXPECTED_SIDECAR)
        self.assertEqual(side["npy_sha256"], hashlib.sha256(npy.read_bytes()).hexdigest())
        self.assertEqual(side["npy_bytes"], npy.stat().st_size)
        self.assertEqual((side["dim"], side["non_finite"]), (3, 0))
        self.assertAlmostEqual(side["norm_min"], 1.0, places=5)
        self.assertAlmostEqual(side["norm_max"], 1.0, places=5)

    def test_missing_sidecar_field_is_refused(self):
        meta = meta_for(4)
        del meta["revision"]
        with self.assertRaises(ValueError):
            embed.write_outputs(self.dir, "m-1", self.vectors, meta)
        self.assertEqual(list(self.dir.iterdir()), [])

    def test_non_finite_rows_are_refused_and_nothing_is_written(self):
        for bad in (np.nan, np.inf):
            v = self.vectors.copy()
            v[2, 1] = bad
            with self.assertRaises(ValueError):
                embed.write_outputs(self.dir, "m-1", v, meta_for(4))
            self.assertEqual(list(self.dir.iterdir()), [])

    def test_wrong_shape_is_refused(self):
        with self.assertRaises(ValueError):
            embed.write_outputs(self.dir, "m-1", self.vectors, meta_for(5))
        self.assertEqual(list(self.dir.iterdir()), [])

    def test_existing_final_file_is_refused_and_left_unchanged(self):
        for name in ("m-1.npy", "m-1.json"):
            with tempfile.TemporaryDirectory() as d:
                (Path(d) / name).write_bytes(b"old")
                with self.assertRaises(FileExistsError):
                    embed.write_outputs(Path(d), "m-1", self.vectors, meta_for(4))
                self.assertEqual((Path(d) / name).read_bytes(), b"old")
                self.assertEqual([p.name for p in Path(d).iterdir()], [name])


class GpuAgreementBase:
    """Each text embedded alone must match its row from one padded batch."""

    slug = ""
    n_texts = 0
    min_free_mib = 0

    @classmethod
    def setUpClass(cls):
        import torch
        if not torch.cuda.is_available():
            raise unittest.SkipTest("CUDA is unavailable")
        free_mib = torch.cuda.mem_get_info()[0] / 2**20
        if free_mib < cls.min_free_mib:
            raise unittest.SkipTest(f"free VRAM {free_mib:.0f} MiB is under {cls.min_free_mib} MiB")
        cls.spec = embed.SPECS[cls.slug]
        if not cached(cls.spec.model_id, "model.safetensors"):
            raise unittest.SkipTest(f"{cls.spec.model_id} is not in the Hugging Face cache")
        cls.model = embed.load_model(cls.spec)

    @classmethod
    def tearDownClass(cls):
        import torch
        del cls.model
        gc.collect()
        torch.cuda.empty_cache()

    def agreement(self):
        texts = SHORT_TEXTS[:self.n_texts]
        alone = np.vstack([embed.embed_documents(self.model, [t], batch_size=1) for t in texts])
        batch = embed.embed_documents(self.model, texts, batch_size=len(texts))
        return batch, (alone * batch).sum(axis=1)


class BgeGpuTests(GpuAgreementBase, unittest.TestCase):
    slug = "bge"
    n_texts = 6
    min_free_mib = 1500

    def test_alone_and_batched_agree(self):
        self.assertEqual(self.model.max_seq_length, 512)
        self.assertEqual(self.model.prompts["query"], embed.query_prompt(self.spec))
        batch, cos = self.agreement()
        self.assertEqual(batch.shape, (6, 384))
        self.assertGreaterEqual(float(cos.min()), 0.999)


class QwenGpuTests(GpuAgreementBase, unittest.TestCase):
    slug = "qwen3"
    n_texts = 4
    # fp32 weights alone take about 2.3 GiB.
    min_free_mib = 3000

    def test_left_padding_and_alone_and_batched_agree(self):
        import torch
        self.assertEqual(next(self.model.parameters()).dtype, torch.float32)
        self.assertEqual(self.model.max_seq_length, 1024)
        self.assertEqual(self.model.prompts["query"], embed.query_prompt(self.spec))
        mask = self.model.tokenize([SHORT_TEXTS[0], SHORT_TEXTS[1]])["attention_mask"]
        self.assertEqual(int(mask[0, 0]), 0, "the shorter text is not padded on the left")
        self.assertEqual(mask[:, -1].tolist(), [1, 1])
        batch, cos = self.agreement()
        self.assertEqual(batch.shape, (4, 1024))
        self.assertGreaterEqual(float(cos.min()), 0.999)


if __name__ == "__main__":
    unittest.main()
