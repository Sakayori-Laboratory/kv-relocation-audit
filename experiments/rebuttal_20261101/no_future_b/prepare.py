#!/usr/bin/env python3
"""Freeze both model plans using tokenization only; no model is loaded."""

from __future__ import annotations

import argparse
import platform
import re
import subprocess
from pathlib import Path

from common import (MODELS, ROOT, PROTOCOL_ID, checkpoint_files, create_json, digest,
                    file_hash, load, read_stream, select_distractors,
                    assign_document_clusters, source_hashes, utc_now)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--smol-model", type=Path, required=True)
    p.add_argument("--qwen-model", type=Path, required=True)
    p.add_argument("--dataset", type=Path, required=True, help="Pinned test parquet file")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--base-commit", help="40-hex base commit for a synchronized directory without .git")
    a = p.parse_args()
    base_commit = a.base_commit
    if base_commit is None:
        base_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if re.fullmatch(r"[0-9a-fA-F]{40}", base_commit) is None:
        raise RuntimeError("--base-commit must contain exactly 40 hexadecimal characters")
    import transformers
    from transformers import AutoTokenizer
    if transformers.__version__ != "5.14.1":
        raise RuntimeError("Use the original Transformers 5.14.1 environment")
    plans = {}
    for name, model_dir in (("smol", a.smol_model), ("qwen", a.qwen_model)):
        old_path = ROOT / MODELS[name]["samples"]
        old = load(old_path)
        samples = old["samples"]
        if len(samples) != 90:
            raise RuntimeError("Expected all original 90 examples")
        tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True, use_fast=True)
        stream, offsets, text = read_stream(a.dataset, tokenizer, old)
        rows = select_distractors(stream, samples, old["warmup"], name)
        formal, controls = rows[:-1], rows[-1:]
        assign_document_clusters(formal, offsets, text)
        plans[name] = {"revision": MODELS[name]["revision"],
                       "original_manifest": MODELS[name]["samples"],
                       "original_manifest_sha256": file_hash(old_path),
                       "model_files": checkpoint_files(model_dir, name),
                       "token_stream_sha256": digest(stream),
                       "source_cluster_count": len({r["source_cluster"] for r in formal}),
                       "formal": formal, "controls": controls}
    m = {"protocol_id": PROTOCOL_ID, "created_at_utc": utc_now(),
         "model_forward_executed_under_this_revision": False,
         "prior_revision_control_forward_executed": True,
         "prior_revision_formal_case_count": 0,
         "source_hashes": source_hashes(),
         "git_commit": base_commit.lower(),
         "python": platform.python_version(), "transformers": transformers.__version__,
         "dataset_sha256": file_hash(a.dataset), "models": plans,
         "execution": {"dtype": "bfloat16", "attention": "eager", "batch_size": 1,
                       "horizons": [1, 4, 16, 64], "timing_claims": False,
                       "bootstrap_resamples": 10000, "bootstrap_seed": 20261101,
                       "primary_metrics": ["top1_disagreement_pp", "mean_kl", "mean_tv", "em64"],
                       "primary_contrast": "no_b_minus_repeated_b",
                       "interval": "paired source-document-cluster percentile bootstrap; pointwise 95%, plus a standardized max-absolute-deviation simultaneous interval for each model's four differences"}}
    m["fingerprint"] = digest(m)
    create_json(a.output, m)
    print({"manifest": str(a.output), "fingerprint": m["fingerprint"],
           "clusters": {k: v["source_cluster_count"] for k, v in plans.items()}})


if __name__ == "__main__":
    main()
