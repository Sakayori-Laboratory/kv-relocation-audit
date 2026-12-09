"""Freeze the R1 selection and implementation without importing a model."""
import argparse
from common import DEFAULT_MANIFEST, OLD_MANIFEST, PROTOCOL_ID, ROOT, create, digest, load, now, selected_cases, source_hashes


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", default=str(DEFAULT_MANIFEST))
    args = parser.parse_args()
    old = load(ROOT / OLD_MANIFEST)
    formal, controls = selected_cases(old)
    m = {"protocol_id": PROTOCOL_ID, "created_at_utc": now(), "source_hashes": source_hashes(),
         "sources": old["sources"], "formal_cases": formal, "control_cases": controls,
         "execution": {"physical_gpu": 1, "dtypes": ["bf16", "fp32"], "horizon": 64,
                       "paths": ["P", "G", "C"], "tf32": False,
                       "bootstrap_resamples": 10000, "analysis_seed": 20261101,
                       "cluster_key": "file_path_sha256", "formal_forward_before_freeze": False,
                       "old_a11_results_known": True, "quality_only": True}}
    m["fingerprint"] = digest(m)
    create(args.manifest, m)
    print(args.manifest, m["fingerprint"])


if __name__ == "__main__":
    main()
