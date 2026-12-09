#!/usr/bin/env python3
"""Create a machine-local A10 formal freeze for a fresh public run.

The submitted aggregate remains bound to its canonical historical receipt.
This helper creates a new receipt for the code and eligibility output present
on the user's machine; it never rewrites or impersonates that historical
receipt.
"""

from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import argparse
import hashlib
import json
import os
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence


PROJECT_ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
sys.path.insert(0, str(EXPERIMENT_DIR))

import run_sdpa_robustness as formal  # noqa: E402

from direct_kv.public_protocols import canonicalized_sha256_file  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical_sha256(value: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def atomic_create(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        raise FileExistsError(f"refusing to overwrite public freeze: {path}")
    temporary_name: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as handle:
            temporary_name = handle.name
            json.dump(payload, handle, indent=2, sort_keys=True, allow_nan=False)
            handle.write("\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary_name, path)
    finally:
        if temporary_name is not None:
            Path(temporary_name).unlink(missing_ok=True)


def build_freeze(eligibility_receipt: Path) -> dict[str, Any]:
    if not eligibility_receipt.is_file():
        raise FileNotFoundError(
            f"eligibility receipt is missing: {eligibility_receipt}"
        )
    receipt = json.loads(eligibility_receipt.read_text(encoding="utf-8"))
    if (
        receipt.get("schema_version") != "sdpa-eligibility-receipt-v1"
        or receipt.get("decision", {}).get("formal_timing_permitted") is not True
    ):
        raise RuntimeError("eligibility receipt does not authorize formal timing")

    bindings = {
        name: canonicalized_sha256_file(path)
        for name, path in formal.formal_binding_paths().items()
    }
    payload: dict[str, Any] = {
        "schema_version": formal.FREEZE_SCHEMA_VERSION,
        "status": "frozen",
        "frozen_at_utc": datetime.now(timezone.utc).isoformat(),
        "formal_model_forwards_before_freeze": 0,
        "protocol_sha256": formal.EXPECTED_FORMAL_PROTOCOL_SHA256,
        "eligibility_receipt_sha256": canonicalized_sha256_file(eligibility_receipt),
        "bound_sha256": bindings,
        "warmup_blocks": formal.WARMUP_BLOCKS,
        "timing_repeats_per_case": formal.TIMING_REPEATS,
        "order_seed": formal.ORDER_SEED,
        "bootstrap_seed": formal.BOOTSTRAP_SEED,
        "bootstrap_resamples": formal.BOOTSTRAP_RESAMPLES,
    }
    payload["canonical_payload_sha256_without_this_field"] = canonical_sha256(payload)
    return payload


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--eligibility-receipt", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    eligibility = args.eligibility_receipt.resolve()
    output = args.output.resolve()
    payload = build_freeze(eligibility)
    atomic_create(output, payload)
    print(
        json.dumps(
            {
                "status": "frozen",
                "output": str(output),
                "eligibility_receipt_sha256": payload["eligibility_receipt_sha256"],
            },
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
