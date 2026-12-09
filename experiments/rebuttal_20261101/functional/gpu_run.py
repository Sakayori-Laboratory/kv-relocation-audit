#!/usr/bin/env python3
"""Frozen generator for the functional repair audit: model inference only; it executes no generated Python code."""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import re
import sys
import tempfile
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PATHS = ("pf_one_chunk", "pf_split", "tx_b1", "suffix50", "pf_suffix50")
CLOSING_FENCE_RULE = "independent_line_0_to_3_spaces_exact_three_backticks_optional_trailing_space_v1"
CLOSING_FENCE = re.compile(r"(?m)^ {0,3}```[ \t]*\r?$")
CONTEXT = {}


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), allow_nan=False).encode()


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(8*1024*1024), b""):
            h.update(chunk)
    return h.hexdigest()


def load(path):
    return json.loads(Path(path).read_text())


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def create_json(path, value):
    """Append-only evidence; interrupted writes never replace a published file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as handle:
            temporary = handle.name
            handle.write(canonical(value)+b"\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.link(temporary, path)
    finally:
        if temporary is not None:
            os.unlink(temporary)


def case_filename(task_id):
    return hashlib.sha256(task_id.encode()).hexdigest()[:20]+".json"


def validate_case(row):
    ids = {key: row[key] for key in ("prefix_ids", "span_ids", "output_prefix_ids")}
    if any(not isinstance(v, list) or not v or
           any(type(t) is not int or t < 0 for t in v) for v in ids.values()):
        raise ValueError("Token arrays must contain nonnegative integers")
    n, length, start = len(ids["prefix_ids"]), len(ids["span_ids"]), row["source_start"]
    if type(start) is not int or start < 0 or start+length > n or not 2 <= length <= 512:
        raise ValueError("Invalid source span bounds or length")
    if (row["N"], row["L"]) != (n, length):
        raise ValueError("Manifest dimensions disagree with token arrays")
    if ids["prefix_ids"][start:start+length] != ids["span_ids"]:
        raise ValueError("Source and copied token IDs must be identical")
    if ids["output_prefix_ids"][-length:] != ids["span_ids"]:
        raise ValueError("Output code prefix must end with copied span")
    if row["token_sha256"] != {key: digest(value) for key, value in ids.items()}:
        raise ValueError("Frozen token digest mismatch")
    forbidden = {"reference_code", "canonical_solution", "test_spec", "test_code", "gold_code"}
    if forbidden.intersection(row):
        raise ValueError("Generator manifest must not expose reference future or tests")


def validate_manifest(path):
    manifest = load(path)
    identity = dict(manifest)
    fingerprint = identity.pop("fingerprint")
    if digest(identity) != fingerprint:
        raise RuntimeError("Manifest fingerprint mismatch")
    for relative, expected in manifest["source_hashes"].items():
        if file_hash(ROOT/relative) != expected:
            raise RuntimeError(f"Frozen source changed: {relative}")
    execution = manifest["execution"]
    if (execution["dtype"], execution["attention"], execution["max_new_tokens"],
            execution["timing_claims"]) != ("bfloat16", "eager", 512, False):
        raise RuntimeError("Unexpected execution contract")
    if (tuple(execution["paths"]) != PATHS or not execution["eos_token_ids"]
            or execution["close_fence"] != "```" or execution["physical_gpu"] != 1
            or execution.get("closing_fence_rule") != CLOSING_FENCE_RULE):
        raise RuntimeError("Unexpected paths or EOS contract")
    for group in ("controls", "cases"):
        if len({r["task_id"] for r in manifest[group]}) != len(manifest[group]):
            raise RuntimeError("Duplicate task IDs within manifest partition")
        for row in manifest[group]:
            validate_case(row)
    return manifest


def closing_fence_start(decoded):
    """Recognize the frozen output delimiter; inline code/string ticks do not stop."""
    match = CLOSING_FENCE.search(decoded)
    return None if match is None else match.start()


def extract_code(decoded, finished_reason):
    """Only fixed closing-fence syntax is removed; no reference-based repair."""
    at = closing_fence_start(decoded)
    return decoded[:at] if at is not None else decoded


def sequence_comparison(left, right):
    if len(left) != 64 or len(right) != 64:
        raise ValueError("Diagnostic trajectory must have 64 tokens")
    equal = [a == b for a, b in zip(left, right)]
    return {"em": {str(h): all(equal[:h]) for h in (1, 4, 16, 64)},
            "token_agreement": sum(equal)/64,
            "first_divergence": next((i+1 for i, same in enumerate(equal) if not same), None)}


def validate_result(result, row, fingerprint, control):
    if (result.get("fingerprint") != fingerprint or result.get("task_id") != row["task_id"]
            or result.get("is_control") is not control or result.get("passed") is not True
            or result.get("token_sha256") != row["token_sha256"]
            or result.get("prefix_cache_unchanged") is not True):
        raise RuntimeError("Saved result identity/correctness mismatch")
    if control:
        if not result.get("correctness") or not all(result["correctness"].values()):
            raise RuntimeError("Failed control cannot be resumed")
        return
    if set(result.get("paths", {})) != set(PATHS):
        raise RuntimeError("Incomplete generated paths")
    for value in result["paths"].values():
        if len(value["diagnostic_ids_64"]) != 64:
            raise RuntimeError("Incomplete diagnostic trajectory")
        if digest(value["diagnostic_ids_64"]) != value["diagnostic_sha256"]:
            raise RuntimeError("Diagnostic token checksum mismatch")
        if (value["finish_reason"] not in ("eos", "closing_fence", "token_limit")
                or value["eligible_for_functional_pass"] is not (value["finish_reason"] != "token_limit")):
            raise RuntimeError("Truncated outputs cannot qualify for functional success")
        if digest(value["generated_ids"]) != value["generated_sha256"]:
            raise RuntimeError("Generated token checksum mismatch")
        reason, step, token = value["finish_reason"], value.get("stop_step"), value.get("stop_token_id")
        generated = value["generated_ids"]
        if (type(step) is not int or not 1 <= step <= 512
                or type(token) is not int or token < 0
                or step != len(generated)+(reason == "eos")
                or value["output_new_token_count"] != len(generated)
                or value["raw_generated_token_count_including_diagnostic_tail"] != max(64, step)):
            raise RuntimeError("Actual output termination and diagnostic tail disagree")
        if generated[:64] != value["diagnostic_ids_64"][:min(64, len(generated))]:
            raise RuntimeError("Output and diagnostic token prefixes disagree")
        if ((reason != "eos" and (not generated or generated[-1] != token))
                or (step <= 64 and value["diagnostic_ids_64"][step-1] != token)):
            raise RuntimeError("Stop token is not present at the recorded generated step")
        raw = value.get("raw_decoded_at_stop")
        if (not isinstance(raw, str) or extract_code(raw, reason) != value["output_code"]
                or (reason == "closing_fence" and closing_fence_start(raw) is None)):
            raise RuntimeError("Saved raw decoded output does not support extracted code")
        if hashlib.sha256(value["output_code"].encode()).hexdigest() != value["output_code_sha256"]:
            raise RuntimeError("Output code checksum mismatch")


def record_failure(error):
    if "output" not in CONTEXT:
        return
    create_json(Path(CONTEXT["output"])/"failures"/f"failure-{time.time_ns()}.json",
                {**CONTEXT, "created_at_utc": utc_now(), "passed": False,
                 "exception_type": type(error).__name__, "message": str(error),
                 "traceback": traceback.format_exc()})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--model-path", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--controls-only", action="store_true")
    args = parser.parse_args()
    CONTEXT.update(output=str(args.output), phase="validation")
    manifest = validate_manifest(args.manifest)
    CONTEXT["fingerprint"] = manifest["fingerprint"]
    if (args.output/"completion.json").exists():
        raise FileExistsError("Completed run cannot be overwritten")
    if list((args.output/"failures").glob("*.json")):
        raise RuntimeError("Failed run requires a documented new execution directory")
    for filename, expected in manifest["model_files"].items():
        if file_hash(args.model_path/filename) != expected:
            raise RuntimeError(f"Checkpoint identity changed: {filename}")
    sys.path.insert(0, str(ROOT/"experiments"))
    sys.path.insert(0, str(ROOT/"src"))
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from gpu_quality_guard import GPU_UUID, snapshot
    if os.environ.get("CUDA_VISIBLE_DEVICES") not in ("1", GPU_UUID):
        raise RuntimeError("Only authorized physical GPU1 may be used")
    gpu_preflight = snapshot(allow_self=True)
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import e1_oracle_benchmark as e1
    import e4_wikitext_replay as e4
    from direct_kv.hf_qwen import clone_dynamic_cache, crop_dynamic_cache, cache_sequence_length
    if transformers.__version__ != "5.14.1":
        raise RuntimeError("Use pinned Transformers 5.14.1 environment")
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        raise RuntimeError("Deterministic CUBLAS configuration required")
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one visible CUDA GPU required")
    torch.manual_seed(20261101)
    torch.cuda.manual_seed_all(20261101)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    torch.set_grad_enabled(False)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True, use_fast=True)
    for row in manifest["controls"]+manifest["cases"]:
        if tokenizer.decode(row["output_prefix_ids"], skip_special_tokens=False,
                            clean_up_tokenization_spaces=False) != row["expected_decoded_prefix"]:
            raise RuntimeError("Frozen code-prefix decoding changed")
    CONTEXT["phase"] = "load_model"
    model = AutoModelForCausalLM.from_pretrained(args.model_path, local_files_only=True,
              dtype=torch.bfloat16, attn_implementation="eager").to("cuda").eval()
    if model.config._attn_implementation != "eager":
        raise RuntimeError("Attention backend changed")
    _, logit_kwargs = e1._last_logit_kwarg(model)
    create_json(args.output/f"invocation-{time.time_ns()}.json", {
        "created_at_utc": utc_now(), "fingerprint": manifest["fingerprint"],
        "manifest_sha256": file_hash(args.manifest), "python": platform.python_version(),
        "torch": torch.__version__, "cuda": torch.version.cuda,
        "transformers": transformers.__version__, "gpu_preflight": gpu_preflight,
        "dtype": "bfloat16", "attention": "eager", "timing_claims": False})

    def endpoint(prefix_cache, span, row, path):
        length, n, source = row["L"], row["N"], row["source_start"]
        if path in ("pf_one_chunk", "tx_b1"):
            return e4._replay_output("pf" if path == "pf_one_chunk" else "tx_b1",
                  model=model, prefix_cache=prefix_cache,
                  source_layers=e1._extract_prefix_layers(prefix_cache), source_start=source,
                  n_value=n, span_ids=span, logit_kwargs=logit_kwargs, finish_phase=lambda _: None)
        k = 1 if path == "pf_split" else (length+1)//2
        mapped_length = length-k
        cache = clone_dynamic_cache(prefix_cache)
        if mapped_length:
            if path == "suffix50":
                mapped = e1._map_source_segment(model=model,
                    source_layers=e1._extract_prefix_layers(prefix_cache),
                    source_start=source, target_start=n, length=mapped_length,
                    qwen2_rotary_cos_sin=e4.native_rotary_cos_sin,
                    remap_post_rope_keys=e4.remap_post_rope_keys, finish_phase=lambda _: None)
                cache = e1._append_cache_in_place(cache, mapped)
            else:
                body = model(span[:, :mapped_length], past_key_values=cache,
                             use_cache=True, **logit_kwargs)
                cache = body.past_key_values
        return model(span[:, mapped_length:], past_key_values=cache, use_cache=True, **logit_kwargs)

    def equal_endpoint(left, right):
        return torch.equal(left.logits, right.logits) and all(
            torch.equal(a.keys, b.keys) and torch.equal(a.values, b.values)
            for a, b in zip(left.past_key_values.layers, right.past_key_values.layers))

    def distribution(left, right):
        lp, lq = torch.log_softmax(left.float(), -1), torch.log_softmax(right.float(), -1)
        if not torch.isfinite(lp).all() or not torch.isfinite(lq).all():
            raise RuntimeError("Non-finite endpoint distribution")
        p, q = lp.exp(), lq.exp()
        return {"kl": float((p*(lp-lq)).sum().clamp_min(0)),
                "tv": float((0.5*(p-q).abs()).sum().clamp(0, 1)),
                "top1_agreement": bool(left.argmax(-1).eq(right.argmax(-1)).item())}

    def generate(initial, row):
        cache = clone_dynamic_cache(initial.past_key_values)
        logits = initial.logits[:, -1, :]
        all_ids, output_ids, finished_reason, output_code = [], None, None, None
        raw_decoded_at_stop, stop_step, stop_token_id = None, None, None
        eos = set(manifest["execution"]["eos_token_ids"])
        for step in range(512):
            if not torch.isfinite(logits).all():
                raise RuntimeError("Non-finite continuation logits")
            token = int(logits.argmax(-1).item())
            all_ids.append(token)
            if finished_reason is None:
                decoded_ids = all_ids[:-1] if token in eos else all_ids
                decoded = tokenizer.decode(row["output_prefix_ids"]+decoded_ids,
                    skip_special_tokens=False, clean_up_tokenization_spaces=False)
                if token in eos or closing_fence_start(decoded) is not None:
                    finished_reason = "eos" if token in eos else "closing_fence"
                    output_ids = list(decoded_ids)
                    raw_decoded_at_stop = decoded
                    stop_step, stop_token_id = len(all_ids), token
                    output_code = extract_code(decoded, finished_reason)
            # Continue only to 64 for a separate fixed-horizon trajectory when
            # the deployable output has already ended. No diagnostic tail is
            # passed to the functional evaluator or counted as output length.
            if finished_reason is not None and len(all_ids) >= 64:
                break
            if step < 511:
                out = model(torch.tensor([[token]], device="cuda", dtype=torch.long),
                            past_key_values=cache, use_cache=True, **logit_kwargs)
                cache, logits = out.past_key_values, out.logits[:, -1, :]
        if finished_reason is None:
            finished_reason, output_ids = "token_limit", list(all_ids)
            raw_decoded_at_stop = tokenizer.decode(row["output_prefix_ids"]+output_ids,
                skip_special_tokens=False, clean_up_tokenization_spaces=False)
            stop_step, stop_token_id = len(all_ids), all_ids[-1]
            output_code = extract_code(raw_decoded_at_stop, finished_reason)
        return {"generated_ids": output_ids, "generated_sha256": digest(output_ids),
                "diagnostic_ids_64": all_ids[:64], "diagnostic_sha256": digest(all_ids[:64]),
                # Raw text precedes fence extraction and excludes terminal EOS;
                # its actual token ID and one-based step are retained separately.
                "raw_decoded_at_stop": raw_decoded_at_stop,
                "stop_step": stop_step, "stop_token_id": stop_token_id,
                "output_code": output_code,
                "output_code_sha256": hashlib.sha256(output_code.encode()).hexdigest(),
                "finish_reason": finished_reason, "output_new_token_count": len(output_ids),
                "eligible_for_functional_pass": finished_reason != "token_limit",
                "raw_generated_token_count_including_diagnostic_tail": len(all_ids)}

    rows = [(True, row) for row in manifest["controls"]]
    if not args.controls_only:
        rows += [(False, row) for row in manifest["cases"]]
    with torch.inference_mode():
        for control, row in rows:
            CONTEXT.update(phase="control" if control else "formal", task_id=row["task_id"])
            destination = args.output/("controls" if control else "cases")/case_filename(row["task_id"])
            if destination.exists():
                validate_result(load(destination), row, manifest["fingerprint"], control)
                continue
            gpu_before = snapshot(allow_self=True)
            prefix = torch.tensor([row["prefix_ids"]], device="cuda", dtype=torch.long)
            span = torch.tensor([row["span_ids"]], device="cuda", dtype=torch.long)
            initial = model(prefix, use_cache=True, **logit_kwargs)
            prefix_cache = initial.past_key_values
            del initial
            saved = [(layer.keys.detach().cpu().clone(), layer.values.detach().cpu().clone())
                     for layer in prefix_cache.layers]
            endpoints = {path: endpoint(prefix_cache, span, row, path) for path in PATHS}
            if any(cache_sequence_length(out.past_key_values) != row["N"]+row["L"]
                   for out in endpoints.values()):
                raise RuntimeError("Post-span endpoint cache length mismatch")
            correctness = {}
            if control:
                repeated = endpoint(prefix_cache, span, row, "pf_split")
                correctness["pf_split_repeat_exact"] = equal_endpoint(endpoints["pf_split"], repeated)
                del repeated
                for path, k in (("pf_split", 1), ("pf_suffix50", (row["L"]+1)//2)):
                    cache = crop_dynamic_cache(endpoints[path].past_key_values, row["N"]+row["L"]-k)
                    restored = model(span[:, -k:], past_key_values=cache, use_cache=True, **logit_kwargs)
                    correctness[path+"_gold_endpoint_exact"] = equal_endpoint(endpoints[path], restored)
                    del restored, cache
                if not all(correctness.values()):
                    raise RuntimeError(f"Endpoint controls failed: {correctness}")
            result = {"fingerprint": manifest["fingerprint"], "task_id": row["task_id"],
                      "created_at_utc": utc_now(), "is_control": control, "passed": True,
                      "token_sha256": row["token_sha256"], "correctness": correctness,
                      "gpu_before": gpu_before, "timing_claims": False}
            if not control:
                result["endpoint_comparisons"] = {
                    "tx_vs_pf_split": distribution(endpoints["pf_split"].logits[:, -1, :],
                                                   endpoints["tx_b1"].logits[:, -1, :]),
                    "suffix_vs_matched_pf": distribution(endpoints["pf_suffix50"].logits[:, -1, :],
                                                         endpoints["suffix50"].logits[:, -1, :]),
                    "pf_split_vs_one_chunk": distribution(endpoints["pf_one_chunk"].logits[:, -1, :],
                                                          endpoints["pf_split"].logits[:, -1, :])}
                result["paths"] = {path: generate(endpoints[path], row) for path in PATHS}
                pairings = (("tx_b1", "pf_split"), ("suffix50", "pf_suffix50"),
                            ("tx_b1", "pf_one_chunk"), ("suffix50", "pf_one_chunk"),
                            ("pf_split", "pf_one_chunk"), ("pf_suffix50", "pf_one_chunk"))
                result["trajectory_comparisons"] = {
                    candidate+"_vs_"+reference: sequence_comparison(
                        result["paths"][reference]["diagnostic_ids_64"],
                        result["paths"][candidate]["diagnostic_ids_64"])
                    for candidate, reference in pairings}
            unchanged = all(torch.equal(k, layer.keys.cpu()) and torch.equal(v, layer.values.cpu())
                            for (k, v), layer in zip(saved, prefix_cache.layers))
            if not unchanged:
                raise RuntimeError("Source prefix cache was modified by a candidate path")
            result["prefix_cache_unchanged"] = True
            result["gpu_after"] = snapshot(allow_self=True)
            validate_result(result, row, manifest["fingerprint"], control)
            create_json(destination, result)
            print({"task_id": row["task_id"], "control": control, "completed_at_utc": utc_now()}, flush=True)
            del prefix, span, endpoints, prefix_cache, saved
            gc.collect()
            torch.cuda.empty_cache()
    if not args.controls_only:
        create_json(args.output/"completion.json", {
            "fingerprint": manifest["fingerprint"], "created_at_utc": utc_now(),
            "manifest_sha256": file_hash(args.manifest),
            "runner_sha256": file_hash(Path(__file__).resolve()),
            "case_count": len(manifest["cases"]), "timing_claims": False,
            "cases": [{"path": "cases/"+case_filename(r["task_id"]),
                       "sha256": file_hash(args.output/"cases"/case_filename(r["task_id"]))}
                      for r in manifest["cases"]],
            "controls": [{"path": "controls/"+case_filename(r["task_id"]),
                          "sha256": file_hash(args.output/"controls"/case_filename(r["task_id"]))}
                         for r in manifest["controls"]]})


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        if not (isinstance(error, SystemExit) and error.code == 0):
            try:
                record_failure(error)
            except Exception as receipt_error:
                print(f"Failed to preserve error receipt: {receipt_error}", file=sys.stderr)
        raise
