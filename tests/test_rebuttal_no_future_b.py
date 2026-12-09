"""CPU-only tests: no model imports, tokenizer downloads or forwards."""

import importlib.util
import copy
import json
import sys
import tempfile
import unittest
from pathlib import Path

SOURCE = Path(__file__).resolve().parents[1] / "experiments/rebuttal_20261101/no_future_b"
sys.path.insert(0, str(SOURCE))
spec = importlib.util.spec_from_file_location("no_b_common", SOURCE / "common.py")
c = importlib.util.module_from_spec(spec)
spec.loader.exec_module(c)


def sample(stream, start=128, sid="s0"):
    r = {"n": 2048, "l": 512, "b": 64, "source_span_start_in_prefix": 128,
         "stream_intervals": {"C": [start-128, start], "A": [start, start+512],
                              "B": [start+512, start+576]},
         "bridge": {"accepted_cyclic_start": 3000, "length": 1344}}
    values = {k: stream[a:b] for k, (a, b) in r["stream_intervals"].items()}
    values["bridge"] = stream[3000:4344]
    values["target_prefix"] = values["C"]+values["A"]+values["B"]+values["bridge"]
    r["token_hashes"] = {k: c.digest(v) for k, v in values.items()}
    return {"sample_id": sid, "regimes": {c.REGIME: r}}


class NoFutureBTests(unittest.TestCase):
    def test_original_warmup_seed_optional_formal_seed_required(self):
        for model in c.MODELS.values():
            original = c.load(c.ROOT / model["samples"])
            self.assertNotIn("content_seed", original["warmup"])
            self.assertIsNone(c.sample_content_seed(original["warmup"], True))
            for row in original["samples"]:
                self.assertEqual(c.sample_content_seed(row, False), row["content_seed"])
            with self.assertRaises(RuntimeError):
                c.sample_content_seed(original["warmup"], False)
        with self.assertRaises(RuntimeError):
            c.sample_content_seed({"content_seed": "not-a-seed"}, False)

    def test_exact_length_and_only_B_changed(self):
        stream = list(range(10000))
        old = sample(stream)
        values, arms, d = c.make_pair(stream, old, 7000)
        self.assertEqual(len(d), 64)
        self.assertEqual(len(arms["no_b"]), 2048)
        self.assertEqual(arms["no_b"][:640], arms["repeated_b"][:640])
        self.assertEqual(arms["no_b"][704:], arms["repeated_b"][704:])
        self.assertFalse(c.contains(arms["no_b"]+values["A"], values["B"]))

    def test_B_distractor_is_rejected(self):
        stream = list(range(10000))
        with self.assertRaises(RuntimeError):
            c.make_pair(stream, sample(stream), 640)

    def test_token_hash_tampering_is_rejected(self):
        stream = list(range(10000))
        old = sample(stream)
        stream[170] += 1
        with self.assertRaises(RuntimeError):
            c.rebuild(stream, old)

    def test_distractor_pool_excludes_all_primary_tokens(self):
        stream = list(range(20000))
        samples = [sample(stream, 128, "s0"), sample(stream, 1000, "s1")]
        warmup = sample(stream, 2000, "warm")
        rows = c.select_distractors(stream, samples, warmup, "test")
        forbidden = c.used_indices(samples+[warmup], len(stream))
        intervals = [tuple(row["distractor_interval"]) for row in rows]
        self.assertEqual(len(set(intervals)), 3)
        for a, b in intervals:
            self.assertFalse(set(range(a, b)) & forbidden)
        self.assertEqual(rows, c.select_distractors(stream, samples, warmup, "test"))

    def test_cross_boundary_subsequence(self):
        self.assertTrue(c.contains([1, 2, 3]+[4, 5], [3, 4]))
        self.assertFalse(c.contains([1, 2], [1, 2, 3]))

    def test_append_only_receipts(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)/"case.json"
            c.create_json(path, {"one": 1})
            with self.assertRaises(FileExistsError):
                c.create_json(path, {"one": 2})
            self.assertEqual(json.loads(path.read_text()), {"one": 1})

    def test_document_clustering_joins_cross_article_windows(self):
        text = " = First =\n" + "x"*1200 + "\n = Second =\n" + "x"*2000
        offsets = [(i, i+1) for i in range(len(text))]
        def row(a, b):
            return {"sample": {"regimes": {c.REGIME: {
                "stream_intervals": {"C": [a, a+1], "B": [b-1, b]}}}}}
        rows = [row(100, 200), row(900, 1500), row(2000, 2100)]
        c.assign_document_clusters(rows, offsets, text)
        self.assertEqual(len({r["source_cluster"] for r in rows}), 1)
        self.assertEqual(len(rows[1]["source_document_char_starts"]), 2)

    def test_cluster_bootstrap_uses_case_weighted_mean(self):
        import analyze
        rows = []
        for cluster, x in [("a", 1), ("a", 1), ("b", 4)]:
            arms = {arm: {"comparisons": {"tx_b1": {k: x for k in analyze.METRICS}}}
                    for arm in ("repeated_b", "no_b")}
            rows.append({"source_cluster": cluster, "arms": arms})
        result = analyze.cluster_summary(rows, resamples=100)
        for metric in result["metrics"].values():
            self.assertEqual(metric["repeated_b"], 2)
            self.assertEqual(metric["no_b_minus_repeated_b"], 0)
            self.assertEqual(metric["difference_simultaneous_95"], [0, 0])

    def test_full_case_validation_rejects_missing_arm_and_wrong_model(self):
        spec_run = importlib.util.spec_from_file_location("no_b_runner_test", SOURCE / "run.py")
        run = importlib.util.module_from_spec(spec_run)
        spec_run.loader.exec_module(run)
        stream = list(range(10000))
        old = sample(stream)
        values, arms, _ = c.make_pair(stream, old, 7000)
        desc = {"sample": old, "source_cluster": "doc-a", "B_sha256": c.digest(values["B"]),
                "arm_token_sha256": {k: c.digest(v) for k, v in arms.items()}}
        sequence = list(range(64))
        result_arms = {}
        for name, history in arms.items():
            ids = {"target_history": history, "copied_span": values["A"],
                   "corpus_B_history": values["B"], "pf_split_greedy": sequence,
                   "pf_one_chunk_greedy": sequence, "tx_b1_greedy": sequence,
                   "teacher_forcing_reference": sequence}
            cmp = {"greedy": run.compare_sequences(sequence, sequence), "em64": 1,
                   "pf_history_steps": [{"top1_agreement": True, "kl": 0, "js": 0, "tv": 0}]*64}
            result_arms[name] = {"private_token_ids": ids, "reference_greedy_sha256": c.digest(sequence),
                                 "comparisons": {"tx_b1": cmp, "pf_one_chunk": cmp},
                                 "secondary_corpus_B": {k: {} for k in ("pf_split", "pf_one_chunk", "tx_b1")}}
        record = {"fingerprint": "f", "model": "smol", "case_id": "s0", "source_cluster": "doc-a",
                  "is_control": False, "paired_source_cache_exact": True, "arms": result_arms}
        c.validate_saved_case(record, desc, "smol", "f")
        bad = copy.deepcopy(record)
        bad["arms"].pop("no_b")
        with self.assertRaises(RuntimeError):
            c.validate_saved_case(bad, desc, "smol", "f")
        with self.assertRaises(RuntimeError):
            c.validate_saved_case(record, desc, "qwen", "f")
        bad = copy.deepcopy(record)
        bad["arms"]["no_b"]["private_token_ids"]["tx_b1_greedy"] = [999]*64
        with self.assertRaises(RuntimeError):
            c.validate_saved_case(bad, desc, "smol", "f")

    def test_failure_receipt_and_failed_control_are_preserved(self):
        spec_run = importlib.util.spec_from_file_location("no_b_failure_test", SOURCE / "run.py")
        run = importlib.util.module_from_spec(spec_run)
        spec_run.loader.exec_module(run)
        with tempfile.TemporaryDirectory() as tmp:
            run.FAILURE_CONTEXT.update(output=tmp, phase="control", model="smol", fingerprint="f")
            run.record_failure(RuntimeError("test control failure"))
            control = Path(tmp)/"controls.json"
            old_bytes = control.read_bytes()
            self.assertFalse(json.loads(old_bytes)["passed"])
            run.record_failure(RuntimeError("another failure"))
            self.assertEqual(control.read_bytes(), old_bytes)
            self.assertEqual(len(list((Path(tmp)/"failures").glob("*.json"))), 2)


if __name__ == "__main__":
    unittest.main()
