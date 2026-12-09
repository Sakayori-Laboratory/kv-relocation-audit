"""Run one immutable quality-only precision-control stage on GPU1."""
from __future__ import annotations

import argparse
import gc
import gzip
import hashlib
import importlib.util
import os
import pickle
import subprocess
import sys
import time
from pathlib import Path

# Must be set before importing torch or initializing a CUDA context.
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

from common import (DEFAULT_MANIFEST, DEFAULT_OUTPUT, OLD_RUNNER, ROOT, comparison_pairs,
                    create, digest, load, now, sequence_metrics, sha, verify)


def import_a11():
    spec = importlib.util.spec_from_file_location("r1_frozen_a11", ROOT / OLD_RUNNER)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def gpu_snapshot(allow_self=False):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from gpu_quality_guard import snapshot
    return snapshot(allow_self=allow_self)


def build_endpoints(a11, model, ids, old, start, end):
    return {"P": a11.endpoint_pf(model, ids, old, start),
            "G": a11.endpoint_pf_split(model, ids, old, start),
            "C": a11.endpoint_pie_b1(model, ids, old, start, end)}


def fixed_history_metrics(a11, model, endpoints, tokens):
    """Three paths, one identical exogenous history; no candidate token feedback."""
    state = {name: a11.Endpoint(ep.logits, a11.clone_cache(ep.cache)) for name, ep in endpoints.items()}
    steps = {pair: [] for pair, _, _ in comparison_pairs()}
    for index, token in enumerate(tokens):
        for pair, reference, candidate in comparison_pairs():
            metrics = a11.distribution_metrics(state[reference].logits, state[candidate].logits)
            if not a11.valid_distribution_payload(metrics):
                raise RuntimeError("invalid distribution metric")
            steps[pair].append(metrics)
        if index + 1 < len(tokens):
            state = {name: a11.advance(model, int(token), ep.cache) for name, ep in state.items()}
    return {"history_tokens": list(tokens), "history_sha256": a11.token_sha256(tokens), "pairs": steps}


def finite_endpoint(torch, endpoint):
    return bool(torch.isfinite(endpoint.logits).all().item() and all(
        torch.isfinite(t).all().item() for layer in endpoint.cache for t in layer))


def bf16_parameter_fingerprint(torch, model):
    """Bind identical parameter values across dtype arms, not analytical buffers."""
    h = hashlib.sha256()
    for name, parameter in model.named_parameters():
        h.update(name.encode())
        h.update(str(tuple(parameter.shape)).encode())
        values = parameter.detach().to(dtype=torch.bfloat16, device="cpu").contiguous()
        h.update(values.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def control_case(a11, torch, model, ids, start, end):
    old = a11.old_cache_for_case(model, ids, start, end)
    original = a11.clone_cache(old)
    endpoints = build_endpoints(a11, model, ids, old, start, end)
    repeated = build_endpoints(a11, model, ids, old, start, end)
    exact = {k: a11.endpoints_exact(endpoints[k], repeated[k]) for k in endpoints}
    finite = {k: finite_endpoint(torch, ep) for k, ep in endpoints.items()}
    lengths = {k: a11.cache_length(ep.cache) for k, ep in endpoints.items()}
    unchanged = all(torch.equal(a, b) for l, r in zip(old, original) for a, b in zip(l, r))
    schedule = a11.distribution_metrics(endpoints["P"].logits, endpoints["G"].logits)
    del repeated, endpoints, original
    # No insertion: old tokens are also the target. Differences here are solely
    # between independently computed numerical schedules with the same prefix.
    old_ids = torch.cat((ids[:, :start], ids[:, end:]), dim=-1)
    prefix = a11.prefix_cache_view(old, int(old_ids.shape[-1]) - 1)
    ident = a11.advance(model, int(old_ids[0, -1]), prefix)
    ident_repeat = a11.advance(model, int(old_ids[0, -1]), prefix)
    body = model(old_ids[:, :-1], use_cache=True)
    fresh = a11.advance(model, int(old_ids[0, -1]), body.past_key_values)
    body_repeat = model(old_ids[:, :-1], use_cache=True)
    fresh_repeat = a11.advance(model, int(old_ids[0, -1]), body_repeat.past_key_values)
    identity_exact = a11.endpoints_exact(ident, ident_repeat)
    fresh_exact = a11.endpoints_exact(fresh, fresh_repeat)
    identity_diag = a11.distribution_metrics(fresh.logits, ident.logits)
    identity_sequence = sequence_metrics(a11.greedy_tokens(model, fresh), a11.greedy_tokens(model, ident))
    identity_finite = finite_endpoint(torch, ident) and finite_endpoint(torch, fresh)
    passed = (all(exact.values()) and all(finite.values()) and unchanged
              and set(lengths.values()) == {int(ids.shape[-1])}
              and identity_exact and fresh_exact and identity_finite)
    return {"passed": passed, "same_schedule_exact": exact, "finite": finite,
            "source_cache_unmodified": unchanged, "endpoint_lengths": lengths,
            "P_vs_G_endpoint": schedule, "identity_repeat_exact": identity_exact,
            "fresh_identity_repeat_exact": fresh_exact,
            "identity_cross_schedule_endpoint": identity_diag,
            "identity_cross_schedule_greedy": identity_sequence}


def formal_case(a11, torch, model, ids, start, end, dtype, bf16_row):
    old = a11.old_cache_for_case(model, ids, start, end)
    versions = [t._version for layer in old for t in layer]
    endpoints = build_endpoints(a11, model, ids, old, start, end)
    finite = {k: finite_endpoint(torch, ep) for k, ep in endpoints.items()}
    lengths = {k: a11.cache_length(ep.cache) for k, ep in endpoints.items()}
    if not all(finite.values()) or set(lengths.values()) != {int(ids.shape[-1])}:
        raise RuntimeError("formal endpoint finite/length control failed")
    unchanged = versions == [t._version for layer in old for t in layer]
    if not unchanged:
        raise RuntimeError("formal source cache was modified in place")
    tokens = {name: a11.greedy_tokens(model, ep) for name, ep in endpoints.items()}
    closed = {pair: sequence_metrics(tokens[reference], tokens[candidate])
              for pair, reference, candidate in comparison_pairs()}
    own = fixed_history_metrics(a11, model, endpoints, tokens["G"])
    if dtype == "bf16":
        common = own
    else:
        common = fixed_history_metrics(a11, model, endpoints, bf16_row["tokens"]["G"])
    return {"tokens": tokens, "token_hashes": {k: a11.token_sha256(v) for k, v in tokens.items()},
            "endpoint_finite": finite, "endpoint_lengths": lengths, "source_cache_versions_unchanged": unchanged,
            "closed_loop": closed, "own_G_history": own, "common_bf16_G_history": common}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    p.add_argument("--stage", choices=["controls", "formal"], required=True)
    p.add_argument("--dtype", choices=["bf16", "fp32"], required=True)
    p.add_argument("--pie-repo", type=Path, required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--model-snapshot", type=Path, required=True)
    args = p.parse_args()
    manifest = verify(args.manifest)
    if os.environ.get("CUDA_VISIBLE_DEVICES") != "1":
        raise RuntimeError("R1 requires CUDA_VISIBLE_DEVICES=1")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") != ":4096:8":
        raise RuntimeError("R1 requires CUBLAS_WORKSPACE_CONFIG=:4096:8")
    out = args.output / args.dtype
    target = out / ("controls.json" if args.stage == "controls" else "completion.json")
    stage_folder = out / ("control_cases" if args.stage == "controls" else "cases")
    if target.exists() or stage_folder.exists():
        raise RuntimeError("refusing existing stage output; preserve evidence and amend explicitly")
    controls = {}
    if args.stage == "formal":
        for dt in ["bf16", "fp32"]:
            cf = args.output / dt / "controls.json"
            cr = load(cf)
            if cr["manifest_sha256"] != sha(args.manifest) or not cr["passed"]:
                raise RuntimeError(f"{dt} controls did not pass for this manifest")
            controls[dt] = sha(cf)
        if args.dtype == "fp32":
            bf16_done = load(args.output / "bf16/completion.json")
            if bf16_done["manifest_sha256"] != sha(args.manifest) or bf16_done["case_count"] != 60:
                raise RuntimeError("complete BF16 formal evidence is required first")
    gpu = gpu_snapshot(False)
    import torch
    import transformers
    if transformers.__version__ != "4.39.1" or torch.cuda.device_count() != 1:
        raise RuntimeError("expected Transformers4.39.1 and exactly one visible GPU")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True)
    torch.set_float32_matmul_precision("highest")
    torch.set_grad_enabled(False)
    a11 = import_a11()
    if sha(args.dataset) != manifest["sources"]["dataset"]["sha256"]:
        raise RuntimeError("PIE dataset hash mismatch")
    a11.validate_external_sources(args.pie_repo, args.model_snapshot, manifest)
    modules = a11.load_author_modules(args.pie_repo)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.model_snapshot, local_files_only=True)
    with gzip.open(args.dataset, "rb") as f:
        raw_data = pickle.load(f)  # Provenance-checked, historical author dataset.
    invocation = {"protocol_id": manifest["protocol_id"], "manifest_sha256": sha(args.manifest),
                  "created_at_utc": now(), "stage": args.stage, "dtype": args.dtype,
                  "runtime": {"python": sys.version, "torch": torch.__version__,
                              "transformers": transformers.__version__, "cuda": torch.version.cuda,
                              "deterministic": True, "tf32": False},
                  "gpu_before": gpu, "control_hashes": controls,
                  "argv": sys.argv, "pid": os.getpid()}
    invfile = args.output / "invocations" / f"{args.stage}-{args.dtype}-{time.time_ns()}.json"
    create(invfile, invocation)
    started = time.perf_counter()
    try:
        # Native analytical buffers at each execution precision.  Quantize ONLY
        # parameters in the FP32 arm so both arms retain historical BF16 weights.
        loading_dtype = torch.bfloat16 if args.dtype == "bf16" else torch.float32
        model = modules[0].LlamaForCausalLM.from_pretrained(
            args.model_snapshot, torch_dtype=loading_dtype, local_files_only=True).eval()
        if args.dtype == "fp32":
            for parameter in model.parameters():
                parameter.data = parameter.data.to(torch.bfloat16).to(torch.float32)
            if any(buffer.is_floating_point() and buffer.dtype != torch.float32 for buffer in model.buffers()):
                raise RuntimeError("FP32 analytical buffers were not initialized natively")
        parameter_hash = bf16_parameter_fingerprint(torch, model)
        reference_model = args.output / "bf16/model-controls.json"
        if args.dtype == "fp32" or args.stage == "formal":
            if parameter_hash != load(reference_model)["bf16_parameter_sha256"]:
                raise RuntimeError("model parameter values differ across runs/dtypes")
        model_receipt = out / f"model-{args.stage}.json"
        create(model_receipt, {"created_at_utc": now(), "manifest_sha256": sha(args.manifest),
               "dtype": args.dtype, "bf16_parameter_sha256": parameter_hash,
               "analytical_buffer_policy": "native_execution_dtype_initialization; only_parameters_BF16_rounded",
               "floating_buffers": {name: str(value.dtype) for name, value in model.named_buffers() if value.is_floating_point()}})
        model = model.cuda()
        expected = torch.bfloat16 if args.dtype == "bf16" else torch.float32
        if any(t.dtype != expected for t in model.parameters()):
            raise RuntimeError("parameter execution dtype mismatch")
        gpu_snapshot(True)
        rows = []
        selected = manifest["control_cases" if args.stage == "controls" else "formal_cases"]
        for ordinal, descriptor in enumerate(selected):
            before = gpu_snapshot(True)
            torch.cuda.reset_peak_memory_stats()
            case_start = time.perf_counter()
            ids, _ = a11.reconstruct_case(descriptor=descriptor, raw_data=raw_data,
                construct_trainable_data=modules[1].construct_trainable_data, tokenizer=tokenizer)
            bf16 = None
            if args.stage == "formal" and args.dtype == "fp32":
                bpath = args.output / "bf16/cases" / f"case-{descriptor['dataset_index']:05d}.json"
                bf16 = load(bpath)
                if bf16["manifest_sha256"] != sha(args.manifest):
                    raise RuntimeError("BF16 reference case identity mismatch")
            if args.stage == "controls":
                result = control_case(a11, torch, model, ids, descriptor["delete_start"], descriptor["delete_end"])
            else:
                result = formal_case(a11, torch, model, ids, descriptor["delete_start"], descriptor["delete_end"], args.dtype, bf16)
            torch.cuda.synchronize()
            row = {"protocol_id": manifest["protocol_id"], "manifest_sha256": sha(args.manifest),
                   "created_at_utc": now(), "dtype": args.dtype, "ordinal": ordinal,
                   "dataset_index": descriptor["dataset_index"], "file_path_sha256": descriptor["file_path_sha256"],
                   "descriptor_sha256": digest(descriptor), "invocation_sha256": sha(invfile),
                   "model_receipt_sha256": sha(model_receipt),
                   "wall_seconds": time.perf_counter() - case_start,
                   "peak_allocated_bytes": torch.cuda.max_memory_allocated(),
                   "gpu_before": before, "gpu_after": gpu_snapshot(True), **result}
            folder = "control_cases" if args.stage == "controls" else "cases"
            path = out / folder / f"case-{descriptor['dataset_index']:05d}.json"
            create(path, row)
            rows.append({"dataset_index": descriptor["dataset_index"], "path": str(path.relative_to(args.output)), "sha256": sha(path)})
            print(f"{args.stage} {args.dtype} {ordinal+1}/{len(selected)} case={descriptor['dataset_index']} wall={row['wall_seconds']:.2f}s", flush=True)
            if args.stage == "controls" and not result["passed"]:
                create(target, {"passed": False, "manifest_sha256": sha(args.manifest), "cases": rows})
                raise RuntimeError("control failed; formal run prohibited")
            del ids, bf16, result, row
            gc.collect()
            torch.cuda.empty_cache()
        create(target, {"protocol_id": manifest["protocol_id"], "manifest_sha256": sha(args.manifest),
                        "passed": True, "dtype": args.dtype, "created_at_utc": now(),
                        "case_count": len(rows), "cases": rows, "invocation_sha256": sha(invfile),
                        "model_receipt_sha256": sha(model_receipt),
                        "wall_seconds": time.perf_counter() - started, "gpu_after": gpu_snapshot(True)})
    except BaseException as exc:
        create(args.output / "failures" / f"{args.stage}-{args.dtype}-{time.time_ns()}.json",
               {"created_at_utc": now(), "manifest_sha256": sha(args.manifest),
                "invocation_sha256": sha(invfile), "error_type": type(exc).__name__, "error": str(exc)})
        raise


if __name__ == "__main__":
    main()
