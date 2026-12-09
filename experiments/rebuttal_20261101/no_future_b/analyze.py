#!/usr/bin/env python3
"""CPU-only, paired source-document-cluster analysis; no gate is refitted."""

from __future__ import annotations

import argparse
from pathlib import Path

from common import create_json, file_hash, load, utc_now, validate_manifest, validate_saved_case

METRICS = ("top1_disagreement_pp", "mean_kl", "mean_tv", "em64")


def cluster_summary(rows, resamples=10000, seed=20261101):
    import numpy as np
    keys = sorted({r["source_cluster"] for r in rows})
    if len(keys) < 2:
        raise RuntimeError("Fewer than two independent source-document clusters")
    arrays = np.array([[[r["arms"][arm]["comparisons"]["tx_b1"][metric]
                         for metric in METRICS]
                        for arm in ("repeated_b", "no_b")] for r in rows], dtype=float)
    sums = np.array([arrays[[r["source_cluster"] == k for r in rows]].sum(0) for k in keys])
    counts = np.array([sum(r["source_cluster"] == k for r in rows) for k in keys])
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(keys), size=(resamples, len(keys)))
    boot = sums[indices].sum(1)/counts[indices].sum(1)[:, None, None]
    observed = arrays.mean(0)
    observed_delta = observed[1]-observed[0]
    delta = boot[:, 1]-boot[:, 0]
    scale = delta.std(0, ddof=1)
    standard = np.divide(delta-observed_delta, scale, out=np.zeros_like(delta), where=scale > 0)
    critical = np.quantile(np.abs(standard).max(1), 0.95)
    result = {"cases": len(rows), "source_document_clusters": len(keys),
              "cluster_sizes": counts.tolist(), "bootstrap_resamples": resamples,
              "bootstrap_seed": seed,
              "simultaneous_family": list(METRICS), "metrics": {}}
    for j, metric in enumerate(METRICS):
        result["metrics"][metric] = {
            "repeated_b": float(observed[0, j]), "no_b": float(observed[1, j]),
            "repeated_b_pointwise_95": np.quantile(boot[:, 0, j], [0.025, 0.975]).tolist(),
            "no_b_pointwise_95": np.quantile(boot[:, 1, j], [0.025, 0.975]).tolist(),
            "no_b_minus_repeated_b": float(observed_delta[j]),
            "difference_pointwise_95": np.quantile(delta[:, j], [0.025, 0.975]).tolist(),
            "difference_simultaneous_95": [float(observed_delta[j]-critical*scale[j]),
                                           float(observed_delta[j]+critical*scale[j])],
        }
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--raw", type=Path, required=True, help="Contains smol/ and qwen/ directories")
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    m = validate_manifest(a.manifest)
    results = {}
    for model, plan in m["models"].items():
        root = a.raw / model
        completion = load(root / "completion.json")
        if (completion["fingerprint"] != m["fingerprint"] or completion["case_count"] != 90
                or completion["model"] != model):
            raise RuntimeError("Missing or mismatched full completion")
        if file_hash(root / "controls.json") != completion["controls_sha256"]:
            raise RuntimeError("Control receipt changed")
        validate_saved_case(load(root / "controls.json"), plan["controls"][0], model,
                            m["fingerprint"], is_control=True)
        if {r["path"] for r in completion["cases"]} != {
                f"cases/{r['sample']['sample_id']}.json" for r in plan["formal"]}:
            raise RuntimeError("Completion does not cover exactly the frozen cases")
        for receipt in completion["cases"]:
            if file_hash(root / receipt["path"]) != receipt["sha256"]:
                raise RuntimeError("Raw case receipt mismatch")
        rows = []
        for descriptor in plan["formal"]:
            row = load(root / "cases" / f"{descriptor['sample']['sample_id']}.json")
            validate_saved_case(row, descriptor, model, m["fingerprint"])
            if row["fingerprint"] != m["fingerprint"] or row["source_cluster"] != descriptor["source_cluster"]:
                raise RuntimeError("Case/cluster identity mismatch")
            if not row["paired_source_cache_exact"]:
                raise RuntimeError("Pair invalidated by source-cache change")
            rows.append(row)
        results[model] = cluster_summary(rows)
        results[model]["secondary"] = {
            arm: {"mean_pf_split_corpus_B_accuracy": sum(r["arms"][arm]["secondary_corpus_B"]["pf_split"]["accuracy"] for r in rows)/90,
                  "mean_tx_corpus_B_accuracy": sum(r["arms"][arm]["secondary_corpus_B"]["tx_b1"]["accuracy"] for r in rows)/90,
                  "pf_one_chunk_vs_split_em64": sum(r["arms"][arm]["comparisons"]["pf_one_chunk"]["em64"] for r in rows)/90}
            for arm in ("repeated_b", "no_b")}
    create_json(a.output, {"protocol_id": m["protocol_id"], "fingerprint": m["fingerprint"],
                          "created_at_utc": utc_now(), "models": results,
                          "timing_claims": False, "frozen_original_gates_changed": False,
                          "interpretation": "A paired geometry sensitivity study, not an equivalence certification; CIs are simultaneous within each model's four planned differences, not across both models."})
    print({model: r["metrics"] for model, r in results.items()})


if __name__ == "__main__":
    main()
