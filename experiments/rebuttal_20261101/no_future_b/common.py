"""Pure-CPU construction and immutable evidence helpers for the paired B audit."""

from __future__ import annotations

import bisect
import hashlib
import json
import math
import os
import re
import tempfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
PROTOCOL_ID = "rebuttal-no-future-b-v1.2"
SELECTION_NAMESPACE = "rebuttal-no-future-b-v1"
REGIME = "primary_n2048_l512"
SEED = 20261101
MODELS = {
    "smol": {
        "samples": "results/e4/wikitext2_replay_sample_manifest.json",
        "checkpoint": "results/environment/remote/model_manifest_smollm2_1.7b.json",
        "revision": "effd688a12921b4cc83e3312b6feb579f70f9c71",
    },
    "qwen": {
        "samples": "results/e5b/qwen_replication_v1/qwen_wikitext2_replay_sample_manifest.json",
        "checkpoint": "results/environment/remote/model_manifest_qwen2.5_1.5b_replication.json",
        "revision": "8faed761d45a263340a0528343f099c05c9a4323",
    },
}
DEPENDENCIES = [
    "experiments/e4_wikitext_replay.py", "experiments/e1_oracle_benchmark.py",
    "experiments/e2_transplant_quality.py", "src/direct_kv/hf_qwen.py",
    "src/direct_kv/hf_rope.py",
]


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def canonical(value):
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                      allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def create_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            temporary = f.name
            f.write(canonical(value) + b"\n")
            f.flush()
            os.fsync(f.fileno())
        os.link(temporary, path)
    finally:
        if temporary is not None:
            os.unlink(temporary)


def load(path):
    return json.loads(Path(path).read_text())


def sample_content_seed(sample, is_control):
    """Original warm-ups have no content seed; formal cases must retain theirs."""
    value = sample.get("content_seed")
    if value is None and is_control:
        return None
    if type(value) is not int:
        raise RuntimeError("Formal sample content_seed must be an integer")
    return value


def source_hashes():
    files = [p for p in HERE.iterdir() if p.suffix in (".py", ".md")]
    files += [ROOT / p for p in DEPENDENCIES]
    files += [HERE.parent / "gpu_quality_guard.py"]
    return {str(p.relative_to(ROOT)): file_hash(p) for p in sorted(files)}


def validate_manifest(path):
    m = load(path)
    identity = dict(m)
    fingerprint = identity.pop("fingerprint")
    if m["protocol_id"] != PROTOCOL_ID or digest(identity) != fingerprint:
        raise RuntimeError("Invalid no-future-B manifest identity")
    for relative, expected in m["source_hashes"].items():
        if file_hash(ROOT / relative) != expected:
            raise RuntimeError(f"Frozen source changed: {relative}")
    return m


def contains(sequence, needle):
    n = len(needle)
    return any(sequence[i:i+n] == needle for i in range(len(sequence)-n+1))


def rebuild(stream, sample):
    r = sample["regimes"][REGIME]
    values = {k: list(stream[a:b]) for k, (a, b) in r["stream_intervals"].items()}
    b = r["bridge"]
    values["bridge"] = [stream[(b["accepted_cyclic_start"]+i) % len(stream)]
                        for i in range(b["length"])]
    values["target_prefix"] = values["C"] + values["A"] + values["B"] + values["bridge"]
    if (r["n"], r["l"], r["b"], r["source_span_start_in_prefix"]) != (2048, 512, 64, 128):
        raise RuntimeError("Unexpected original primary geometry")
    for name, ids in values.items():
        if digest(ids) != r["token_hashes"][name]:
            raise RuntimeError(f"Original token hash mismatch: {sample['sample_id']} {name}")
    return values


def used_indices(samples, total):
    result = set()
    for sample in samples:
        r = sample["regimes"][REGIME]
        for a, b in r["stream_intervals"].values():
            result.update(range(a, b))
        b = r["bridge"]
        result.update((b["accepted_cyclic_start"]+i) % total for i in range(b["length"]))
    return result


def make_pair(stream, sample, distractor_start):
    v = rebuild(stream, sample)
    d = list(stream[distractor_start:distractor_start+64])
    if len(d) != 64:
        raise RuntimeError("Distractor length must be exactly 64")
    original = v["target_prefix"]
    no_b = v["C"] + v["A"] + d + v["bridge"]
    if contains(no_b + v["A"], v["B"]):
        raise RuntimeError("Original future B remains verbatim in the no-B history")
    if len(original) != 2048 or len(no_b) != 2048:
        raise RuntimeError("Pair length changed")
    if original[:640] != no_b[:640] or original[704:] != no_b[704:]:
        raise RuntimeError("Pair changes tokens outside the future-B window")
    return v, {"repeated_b": original, "no_b": no_b}, d


def select_distractors(stream, samples, warmup, model):
    # The pool excludes every primary context, source continuation and warm-up.
    forbidden = used_indices(samples + [warmup], len(stream))
    pool = [a for a in range(0, len(stream)-63, 64)
            if all(i not in forbidden for i in range(a, a+64))]
    selected = set()
    result = []
    for sample in samples + [warmup]:
        order = sorted(pool, key=lambda a: digest([SELECTION_NAMESPACE, model, sample["sample_id"], a]))
        for a in order:
            if a in selected:
                continue
            try:
                values, arms, d = make_pair(stream, sample, a)
            except RuntimeError:
                continue
            selected.add(a)
            result.append({"sample": sample, "distractor_interval": [a, a+64],
                           "distractor_sha256": digest(d),
                           "arm_token_sha256": {k: digest(v) for k, v in arms.items()},
                           "B_sha256": digest(values["B"])})
            break
        else:
            raise RuntimeError(f"Cannot construct a valid no-B pair for {sample['sample_id']}; "
                               "stop before model execution, do not replace the original case")
    return result


def assign_document_clusters(rows, token_offsets, text):
    # WikiText top-level titles have exactly one '=' on each side. Section
    # headings (==) do not create new articles. IDs are character starts.
    starts = [m.start() for m in re.finditer(r"(?m)^ = [^=\n].*? =\s*$", text)]
    if not starts:
        raise RuntimeError("No top-level WikiText document headings found")
    boundaries = [0] + [x for x in starts if x != 0]
    groups = []
    for row in rows:
        intervals = row["sample"]["regimes"][REGIME]["stream_intervals"]
        a = intervals["C"][0]
        b = intervals["B"][1]
        docs = sorted({boundaries[bisect.bisect_right(boundaries, token_offsets[i][0])-1]
                       for i in range(a, b)})
        row["source_document_char_starts"] = docs
        groups.append(set(docs))
    # Cases that cross article boundaries connect both articles. Never pretend
    # overlapping source windows are independent examples.
    changed = True
    while changed:
        changed = False
        for i in range(len(groups)):
            for j in range(i):
                if groups[i] & groups[j] and groups[i] != groups[j]:
                    union = groups[i] | groups[j]
                    groups[i] = groups[j] = union
                    changed = True
    for row, group in zip(rows, groups):
        row["source_cluster"] = "doc-" + digest(sorted(group))[:16]


def read_stream(dataset_path, tokenizer, original):
    import pyarrow.parquet as pq
    if file_hash(dataset_path) != original["dataset"]["sha256"]:
        raise RuntimeError("Dataset checksum mismatch")
    texts = pq.read_table(dataset_path, columns=["text"]).column("text").to_pylist()
    text = "\n".join(texts)
    if hashlib.sha256(text.encode()).hexdigest() != original["dataset"]["joined_utf8_sha256"]:
        raise RuntimeError("Joined dataset text mismatch")
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    stream = list(encoded["input_ids"])
    if digest(stream) != original["token_stream_sha256"]:
        raise RuntimeError("Tokenizer stream differs from frozen original")
    return stream, encoded["offset_mapping"], text


def checkpoint_files(model_dir, model):
    original = load(ROOT / MODELS[model]["checkpoint"])
    rows = original["files"]
    checked = {}
    for item in rows:
        p = Path(model_dir) / item["path"]
        expected = item["sha256"]
        if file_hash(p) != expected:
            raise RuntimeError(f"Checkpoint checksum mismatch: {p.name}")
        checked[item["path"]] = expected
    return checked


def validate_saved_case(record, descriptor, model, fingerprint, is_control=False):
    """Do not resume from partial, foreign, or token-inconsistent case files."""
    if (record.get("fingerprint") != fingerprint or record.get("model") != model
            or record.get("case_id") != descriptor["sample"]["sample_id"]
            or record.get("source_cluster") != descriptor.get("source_cluster")
            or record.get("is_control") is not is_control
            or record.get("paired_source_cache_exact") is not True):
        raise RuntimeError("Saved case identity or paired-source control mismatch")
    if is_control and record.get("passed") is not True:
        raise RuntimeError("A failed control cannot be resumed or overwritten")
    arms = record.get("arms", {})
    if set(arms) != {"repeated_b", "no_b"}:
        raise RuntimeError("Saved case does not contain both complete paired arms")
    for arm, result in arms.items():
        ids = result.get("private_token_ids", {})
        lengths = {"target_history": 2048, "copied_span": 512, "corpus_B_history": 64,
                   "pf_split_greedy": 64, "pf_one_chunk_greedy": 64, "tx_b1_greedy": 64,
                   "teacher_forcing_reference": 64}
        if set(ids) != set(lengths) or any(len(ids[key]) != n for key, n in lengths.items()):
            raise RuntimeError("Full private token histories are missing or truncated")
        if (digest(ids["target_history"]) != descriptor["arm_token_sha256"][arm]
                or ids["copied_span"] != ids["target_history"][128:640]
                or digest(ids["corpus_B_history"]) != descriptor["B_sha256"]
                or ids["teacher_forcing_reference"] != ids["pf_split_greedy"]
                or digest(ids["pf_split_greedy"]) != result["reference_greedy_sha256"]):
            raise RuntimeError("Private histories disagree with frozen or generated hashes")
        comparisons = result.get("comparisons", {})
        if set(comparisons) != {"pf_one_chunk", "tx_b1"}:
            raise RuntimeError("Saved case lacks a comparison path")
        for path, comparison in comparisons.items():
            greedy = comparison["greedy"]
            equal = [a == b for a, b in zip(ids["pf_split_greedy"], ids[path+"_greedy"])]
            if (greedy["reference_sha256"] != digest(ids["pf_split_greedy"])
                    or greedy["candidate_sha256"] != digest(ids[path+"_greedy"])
                    or greedy["equal_by_step"] != equal
                    or greedy["em"] != {str(h): all(equal[:h]) for h in (1, 4, 16, 64)}
                    or comparison["em64"] != int(all(equal))):
                raise RuntimeError("Saved greedy metrics disagree with full sequences")
            steps = comparison["pf_history_steps"]
            if len(steps) != 64 or any(not isinstance(x["top1_agreement"], bool)
                                     or any(not math.isfinite(float(x[k])) for k in ("kl", "js", "tv"))
                                     for x in steps):
                raise RuntimeError("Saved aligned history metrics are incomplete/nonfinite")
        if set(result.get("secondary_corpus_B", {})) != {"pf_split", "pf_one_chunk", "tx_b1"}:
            raise RuntimeError("Saved secondary corpus paths are incomplete")
        if is_control and (set(result["correctness"]) != {
                "pf_split_repeat_exact", "recipient_gold_boundary_exact"}
                or not all(result["correctness"].values())):
            raise RuntimeError("Saved correctness checks did not all pass")
