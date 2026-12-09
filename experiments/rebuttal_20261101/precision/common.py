"""CPU-only helpers for the separately frozen precision control."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
PROTOCOL_ID = "rebuttal-r1-precision-20261101-v1.1"
NAMESPACE = "r1-precision-20261101:"
OLD_MANIFEST = "results/a11/pie_dual_contract_v1_1/manifest.json"
OLD_RUNNER = "experiments/pie_dual_contract/run.py"
DEFAULT_MANIFEST = ROOT / "results/rebuttal_20261101/precision/manifest_v1_1.json"
DEFAULT_OUTPUT = ROOT / "results/rebuttal_20261101/precision/raw_v1_1"


def now():
    return datetime.now(timezone.utc).isoformat().replace("+00:00", "Z")


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def create(path, value):
    """Exclusive atomic publication; never overwrites evidence."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    name = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False) as f:
            name = f.name
            json.dump(value, f, ensure_ascii=False, sort_keys=True, allow_nan=False)
            f.write("\n")
            f.flush()
            os.fsync(f.fileno())
        os.link(name, path)
    finally:
        if name is not None:
            os.unlink(name)


def selected_cases(old):
    formal = sorted(old["selection"]["formal_cases"], key=lambda c: hashlib.sha256(
        (NAMESPACE + str(c["dataset_index"])).encode()).hexdigest())[:60]
    controls = sorted(old["selection"]["control_cases"], key=lambda c: (c["prompt_length"], c["dataset_index"]))
    controls = [controls[0], controls[len(controls) // 2], controls[-1]]
    if len(formal) != 60 or len({c["dataset_index"] for c in formal + controls}) != 63:
        raise RuntimeError("invalid or overlapping case selection")
    return formal, controls


def source_hashes():
    paths = list(HERE.glob("*.py")) + [HERE / "PROTOCOL.md", ROOT / OLD_MANIFEST, ROOT / OLD_RUNNER,
        HERE.parent / "gpu_quality_guard.py"]
    return {str(p.relative_to(ROOT)): sha(p) for p in sorted(paths)}


def verify(path):
    m = load(path)
    payload = dict(m)
    fingerprint = payload.pop("fingerprint")
    if m["protocol_id"] != PROTOCOL_ID or digest(payload) != fingerprint:
        raise RuntimeError("manifest identity mismatch")
    if source_hashes() != m["source_hashes"]:
        raise RuntimeError("source or protocol changed after freeze")
    return m


def sequence_metrics(ref, cand):
    if len(ref) != 64 or len(cand) != 64:
        raise ValueError("expected exactly 64 generated tokens")
    eq = [a == b for a, b in zip(ref, cand)]
    return {"em": {str(h): all(eq[:h]) for h in [1, 4, 16, 64]},
            "token_agreement": sum(eq) / 64, "first_mismatch": next((i+1 for i,v in enumerate(eq) if not v), None)}


def comparison_pairs():
    return [("C_G", "G", "C"), ("G_P", "P", "G"), ("C_P", "P", "C")]
