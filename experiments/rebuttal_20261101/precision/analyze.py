"""Paired, file-cluster bootstrap for the precision/schedule control."""
from __future__ import annotations

import argparse
from pathlib import Path
import numpy as np

from common import DEFAULT_MANIFEST, DEFAULT_OUTPUT, comparison_pairs, create, load, now, sha, verify


def metric_vector(row):
    out = {}
    for pair, _, _ in comparison_pairs():
        closed = row["closed_loop"][pair]
        out[f"{pair}/EM64"] = float(closed["em"]["64"])
        out[f"{pair}/greedy_token_agreement"] = float(closed["token_agreement"])
        for history in ["own_G_history", "common_bf16_G_history"]:
            steps = row[history]["pairs"][pair]
            if len(steps) != 64:
                raise ValueError("incomplete teacher-forced trajectory")
            prefix = f"{pair}/{history}/"
            out[prefix + "top1_disagreement"] = np.mean([not s["top1_agreement"] for s in steps]).item()
            out[prefix + "TV"] = np.mean([s["total_variation"] for s in steps]).item()
            out[prefix + "KL"] = np.mean([s["kl_reference_to_candidate"] for s in steps]).item()
            out[prefix + "JS"] = np.mean([s["js"] for s in steps]).item()
    return out


def bootstrap_table(rows_bf, rows_fp, resamples=10000, seed=20261101):
    """Resample whole original files, preserving each dtype/case pairing."""
    keys = sorted(metric_vector(rows_bf[0]))
    a = np.array([[metric_vector(row)[key] for key in keys] for row in rows_bf])
    b = np.array([[metric_vector(row)[key] for key in keys] for row in rows_fp])
    if not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("non-finite summary input")
    cluster = {}
    for i, row in enumerate(rows_bf):
        cluster.setdefault(row["file_path_sha256"], []).append(i)
    groups = [np.array(v) for _, v in sorted(cluster.items())]
    rng = np.random.default_rng(seed)
    dist = np.empty((resamples, 3, len(keys)))
    for r in range(resamples):
        ix = np.concatenate([groups[g] for g in rng.integers(0, len(groups), len(groups))])
        dist[r, 0] = a[ix].mean(0)
        dist[r, 1] = b[ix].mean(0)
        dist[r, 2] = (b[ix] - a[ix]).mean(0)
    intervals = np.quantile(dist, [.025, .975], axis=0)
    point = np.stack([a.mean(0), b.mean(0), (b-a).mean(0)])
    return {"case_count": len(rows_bf), "file_clusters": len(groups),
            "interval_type": "paired file-cluster bootstrap, pointwise 95% percentile",
            "resamples": resamples, "seed": seed,
            "metrics": {key: {name: {"mean": float(point[j, k]),
                "ci95": [float(intervals[0, j, k]), float(intervals[1, j, k])]}
                for j, name in enumerate(["bf16", "fp32", "fp32_minus_bf16"])} for k, key in enumerate(keys)}}


def read_rows(manifest, output, dtype, manifest_sha):
    completion = load(output / dtype / "completion.json")
    expected = manifest["formal_cases"]
    if completion["manifest_sha256"] != manifest_sha or completion["case_count"] != len(expected):
        raise ValueError("missing or mismatched completion")
    by_id = {r["dataset_index"]: r for r in completion["cases"]}
    if set(by_id) != {d["dataset_index"] for d in expected}:
        raise ValueError("case set changed")
    rows = []
    for d in expected:
        r = by_id[d["dataset_index"]]
        path = output / r["path"]
        if sha(path) != r["sha256"]:
            raise ValueError("case hash mismatch")
        row = load(path)
        if row["manifest_sha256"] != manifest_sha or row["dtype"] != dtype:
            raise ValueError("case precision/manifest mismatch")
        if row["file_path_sha256"] != d["file_path_sha256"]:
            raise ValueError("clustering identity mismatch")
        if not all(len(v) == 64 for v in row["tokens"].values()):
            raise ValueError("missing complete outputs")
        rows.append(row)
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--analysis", type=Path, default=DEFAULT_OUTPUT.parent / "analysis.json")
    args = p.parse_args()
    m = verify(args.manifest)
    rows = {dt: read_rows(m, args.output, dt, sha(args.manifest)) for dt in ["bf16", "fp32"]}
    for bf, fp in zip(rows["bf16"], rows["fp32"]):
        if bf["dataset_index"] != fp["dataset_index"]:
            raise ValueError("unpaired rows")
        if bf["tokens"]["G"] != fp["common_bf16_G_history"]["history_tokens"]:
            raise ValueError("cross-precision common history mismatch")
    table = bootstrap_table(rows["bf16"], rows["fp32"], m["execution"]["bootstrap_resamples"], m["execution"]["analysis_seed"])
    result = {"protocol_id": m["protocol_id"], "created_at_utc": now(),
              "manifest_sha256": sha(args.manifest),
              "completion_hashes": {dt: sha(args.output / dt / "completion.json") for dt in rows},
              **table,
              "interpretation": ["Robustness control for numerical precision; FP32 is not exact arithmetic.",
                  "The main cross-precision comparison uses the same BF16 G history; EM of independent greedy decoding is reported separately.",
                  "Intervals are pointwise and descriptive; this analysis changes no frozen quality or latency gate."]}
    create(args.analysis, result)
    print(str(args.analysis))
    for pair, _, _ in comparison_pairs():
        for key in [f"{pair}/EM64", f"{pair}/common_bf16_G_history/TV", f"{pair}/common_bf16_G_history/top1_disagreement"]:
            print(key, result["metrics"][key])


if __name__ == "__main__":
    main()
