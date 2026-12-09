#!/usr/bin/env python3
"""Run the frozen, quality-only, paired future-B removal audit on one GPU."""

from __future__ import annotations

import argparse
import gc
import os
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

from common import (ROOT, MODELS, create_json, digest, file_hash, load, make_pair,
                    read_stream, utc_now, validate_manifest, validate_saved_case,
                    sample_content_seed)

sys.path.insert(0, str(ROOT / "experiments"))
sys.path.insert(0, str(ROOT / "src"))
FAILURE_CONTEXT = {}


def record_failure(error):
    """Preserve interruptions and failed controls without replacing any evidence."""
    if "output" not in FAILURE_CONTEXT:
        return
    root = Path(FAILURE_CONTEXT["output"])
    payload = {**FAILURE_CONTEXT, "created_at_utc": utc_now(),
               "exception_type": type(error).__name__, "message": str(error),
               "traceback": traceback.format_exc(), "passed": False}
    create_json(root / "failures" / f"failure-{time.time_ns()}.json", payload)
    if FAILURE_CONTEXT.get("phase") == "control" and not (root / "controls.json").exists():
        create_json(root / "controls.json", payload)


def gpu_snapshot(physical):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from gpu_quality_guard import GPU_UUID, snapshot
    if physical != 1 or os.environ.get("CUDA_VISIBLE_DEVICES") not in ("1", GPU_UUID):
        raise RuntimeError("Only authorized physical GPU1 may be used")
    return snapshot(allow_self=True)


def compare_sequences(reference, candidate):
    if len(reference) != 64 or len(candidate) != 64:
        raise RuntimeError("Each greedy continuation must contain 64 tokens")
    equal = [a == b for a, b in zip(reference, candidate)]
    return {"reference_sha256": digest(reference), "candidate_sha256": digest(candidate),
            "equal_by_step": equal, "token_agreement": sum(equal)/64,
            "first_divergence": next((i+1 for i, x in enumerate(equal) if not x), None),
            "em": {str(h): all(equal[:h]) for h in (1, 4, 16, 64)}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--physical-gpu", type=int, default=1)
    a = p.parse_args()
    FAILURE_CONTEXT.update(output=str(a.output), model=a.model, phase="validation")
    m = validate_manifest(a.manifest)
    FAILURE_CONTEXT["fingerprint"] = m["fingerprint"]
    plan = m["models"][a.model]
    if (a.output / "completion.json").exists():
        raise FileExistsError("This model run already has a completion receipt; overwrite is forbidden")
    controls_path = a.output / "controls.json"
    controls_done = controls_path.exists()
    if controls_done:
        validate_saved_case(load(controls_path), plan["controls"][0], a.model,
                            m["fingerprint"], is_control=True)
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer
    import e4_wikitext_replay as e4
    import e1_oracle_benchmark as e1
    from direct_kv.hf_qwen import clone_dynamic_cache, crop_dynamic_cache, cache_sequence_length
    if transformers.__version__ != "5.14.1":
        raise RuntimeError("Original Transformers 5.14.1 environment required")
    for name, expected in plan["model_files"].items():
        if file_hash(a.model_path / name) != expected:
            raise RuntimeError(f"Model identity changed: {name}")
    old_path = ROOT / plan["original_manifest"]
    if file_hash(old_path) != plan["original_manifest_sha256"]:
        raise RuntimeError("Original sample manifest changed")
    old = load(old_path)
    tokenizer = AutoTokenizer.from_pretrained(a.model_path, local_files_only=True, use_fast=True)
    stream, _, _ = read_stream(a.dataset, tokenizer, old)
    for row in plan["formal"] + plan["controls"]:
        _, arms, distractor = make_pair(stream, row["sample"], row["distractor_interval"][0])
        if digest(distractor) != row["distractor_sha256"] or {
                k: digest(v) for k, v in arms.items()} != row["arm_token_sha256"]:
            raise RuntimeError("Frozen paired tokens changed")
    before = gpu_snapshot(a.physical_gpu)
    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Exactly one visible CUDA GPU is required")
    torch.manual_seed(20261101)
    torch.cuda.manual_seed_all(20261101)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.use_deterministic_algorithms(True)
    if os.environ.get("CUBLAS_WORKSPACE_CONFIG") not in (":4096:8", ":16:8"):
        raise RuntimeError("Set CUBLAS_WORKSPACE_CONFIG=:4096:8 before launch")
    torch.set_grad_enabled(False)
    FAILURE_CONTEXT["phase"] = "load_model"
    model = AutoModelForCausalLM.from_pretrained(
        a.model_path, local_files_only=True, dtype=torch.bfloat16,
        attn_implementation="eager").to("cuda").eval()
    if model.config._attn_implementation != "eager":
        raise RuntimeError("Attention backend changed")
    _, kwargs = e1._last_logit_kwarg(model)
    invocation = {"created_at_utc": utc_now(), "manifest_sha256": file_hash(a.manifest),
                  "fingerprint": m["fingerprint"], "model": a.model, "gpu_preflight": before,
                  "python": platform.python_version(), "torch": torch.__version__,
                  "cuda": torch.version.cuda, "transformers": transformers.__version__,
                  "dtype": str(next(model.parameters()).dtype), "attention": "eager",
                  "logit_kwargs": kwargs, "timing_claims": False}
    a.output.mkdir(parents=True, exist_ok=True)
    create_json(a.output / f"invocation-{time.time_ns()}.json", invocation)

    def distributions(p_logits, q_logits):
        p_log = torch.log_softmax(p_logits.float(), dim=-1)
        q_log = torch.log_softmax(q_logits.float(), dim=-1)
        if not torch.isfinite(p_log).all() or not torch.isfinite(q_log).all():
            raise RuntimeError("Non-finite prediction distribution")
        p_prob, q_prob = p_log.exp(), q_log.exp()
        mix = torch.logaddexp(p_log, q_log) - 0.6931471805599453
        return {"kl": float((p_prob*(p_log-q_log)).sum().clamp_min(0)),
                "js": float((0.5*(p_prob*(p_log-mix)+q_prob*(q_log-mix))).sum().clamp_min(0)),
                "tv": float((0.5*(p_prob-q_prob).abs().sum()).clamp(0, 1)),
                "top1_agreement": bool(p_logits.argmax(-1).eq(q_logits.argmax(-1)).item())}

    def initial(prefix_cache, span, path):
        if path == "pf_split":
            body = model(span[:, :-1], past_key_values=clone_dynamic_cache(prefix_cache),
                         use_cache=True, **kwargs)
            return model(span[:, -1:], past_key_values=body.past_key_values,
                         use_cache=True, **kwargs)
        return e4._replay_output(
            "pf" if path == "pf_one_chunk" else "tx_b1", model=model,
            prefix_cache=prefix_cache, source_layers=e1._extract_prefix_layers(prefix_cache),
            source_start=128, n_value=2048, span_ids=span, logit_kwargs=kwargs,
            finish_phase=lambda _: None)

    def equal_endpoint(left, right):
        return (torch.equal(left.logits, right.logits)
                and all(torch.equal(a.keys, b.keys) and torch.equal(a.values, b.values)
                        for a, b in zip(left.past_key_values.layers, right.past_key_values.layers)))

    def assess_arm(prefix_ids, span_ids, corpus_ids, control):
        output = model(prefix_ids, use_cache=True, **kwargs)
        prefix_cache = output.past_key_values
        del output
        source = [(layer.keys[..., 128:640, :].detach().cpu().clone(),
                   layer.values[..., 128:640, :].detach().cpu().clone())
                  for layer in prefix_cache.layers]
        endpoints = {path: initial(prefix_cache, span_ids, path)
                     for path in ("pf_split", "pf_one_chunk", "tx_b1")}
        if any(cache_sequence_length(o.past_key_values) != 2560 for o in endpoints.values()):
            raise RuntimeError("Endpoint cache length mismatch")
        correctness = {}
        if control:
            repeat = initial(prefix_cache, span_ids, "pf_split")
            correctness["pf_split_repeat_exact"] = equal_endpoint(endpoints["pf_split"], repeat)
            del repeat
            # Gold mapped-state endpoint: ordinary boundary forward from the
            # recipient-correct cache after L-1 tokens must reproduce PF-split.
            gold_prefix = crop_dynamic_cache(endpoints["pf_split"].past_key_values, 2559)
            restored = model(span_ids[:, -1:], past_key_values=gold_prefix, use_cache=True, **kwargs)
            correctness["recipient_gold_boundary_exact"] = equal_endpoint(endpoints["pf_split"], restored)
            del restored, gold_prefix
            if not all(correctness.values()):
                raise RuntimeError(f"Correctness control failed: {correctness}")
        del prefix_cache
        # All primary comparisons follow this arm's own PF-split greedy history.
        current = {key: (out.logits[:, -1, :], clone_dynamic_cache(out.past_key_values))
                   for key, out in endpoints.items()}
        arrays = {key: [] for key in ("pf_one_chunk", "tx_b1")}
        ref_tokens = []
        for step in range(64):
            ref_logit = current["pf_split"][0]
            for path in arrays:
                arrays[path].append(distributions(ref_logit, current[path][0]))
            token = int(ref_logit.argmax(-1).item())
            ref_tokens.append(token)
            if step < 63:
                token_tensor = torch.tensor([[token]], device="cuda", dtype=torch.long)
                for path, (_, cache) in current.items():
                    out = model(token_tensor, past_key_values=cache, use_cache=True, **kwargs)
                    current[path] = (out.logits[:, -1, :], out.past_key_values)
        del current
        comparisons = {}
        sequences = {"pf_split_greedy": ref_tokens, "teacher_forcing_reference": ref_tokens}
        for path in arrays:
            greedy = e4.greedy_continuation_64(model, endpoints[path], logit_kwargs=kwargs)
            sequences[path+"_greedy"] = greedy
            seq = compare_sequences(ref_tokens, greedy)
            values = arrays[path]
            comparisons[path] = {"pf_history_steps": values, "greedy": seq,
                                 "top1_disagreement_pp": 100*(1-sum(x["top1_agreement"] for x in values)/64),
                                 "mean_kl": sum(x["kl"] for x in values)/64,
                                 "mean_tv": sum(x["tv"] for x in values)/64,
                                 "em64": int(seq["em"]["64"])}
        # Corpus-B accuracy is secondary: it is measured along actual B in both
        # arms and must not be used to infer fidelity if both models hit a floor.
        corpus = {}
        for path, endpoint in endpoints.items():
            tail = model(corpus_ids[:, :-1], past_key_values=clone_dynamic_cache(endpoint.past_key_values),
                         use_cache=True)
            logits = torch.cat((endpoint.logits[:, -1:, :], tail.logits), dim=1).float()
            predictions = logits.argmax(-1)
            corpus[path] = {"accuracy": float(predictions.eq(corpus_ids).float().mean()),
                            "correct_by_step": predictions.eq(corpus_ids)[0].tolist(),
                            "mean_nll": float(-torch.log_softmax(logits, -1).gather(
                                -1, corpus_ids.unsqueeze(-1)).mean())}
            del tail, logits
        sequences.update(target_history=prefix_ids[0].cpu().tolist(),
                         copied_span=span_ids[0].cpu().tolist(),
                         corpus_B_history=corpus_ids[0].cpu().tolist())
        return {"comparisons": comparisons, "secondary_corpus_B": corpus,
                "private_token_ids": sequences,
                "reference_greedy_sha256": digest(ref_tokens), "correctness": correctness}, source

    ordered = ([] if controls_done else [(True, r) for r in plan["controls"]])
    ordered += [(False, r) for r in plan["formal"]]
    started = time.monotonic()
    with torch.inference_mode():
        for is_control, row in ordered:
            case_id = row["sample"]["sample_id"]
            content_seed = sample_content_seed(row["sample"], is_control)
            FAILURE_CONTEXT.update(phase="control" if is_control else "formal",
                                   case_id=case_id, is_control=is_control,
                                   source_cluster=row.get("source_cluster"))
            destination = controls_path if is_control else a.output / "cases" / f"{case_id}.json"
            if destination.exists():
                old_result = load(destination)
                validate_saved_case(old_result, row, a.model, m["fingerprint"], is_control)
                continue
            before_case = gpu_snapshot(a.physical_gpu)
            values, arms, _ = make_pair(stream, row["sample"], row["distractor_interval"][0])
            span_ids = torch.tensor([values["A"]], device="cuda", dtype=torch.long)
            corpus_ids = torch.tensor([values["B"]], device="cuda", dtype=torch.long)
            arm_results = {}
            old_source = None
            for arm in ("repeated_b", "no_b"):
                prefix_ids = torch.tensor([arms[arm]], device="cuda", dtype=torch.long)
                result, source = assess_arm(prefix_ids, span_ids, corpus_ids, is_control)
                if old_source is not None:
                    if not all(torch.equal(x, y) for l, r in zip(old_source, source)
                               for x, y in zip(l, r)):
                        raise RuntimeError("Source-A K/V changed despite identical causal prefix and shape")
                old_source = source
                arm_results[arm] = result
                del prefix_ids
                gc.collect()
                torch.cuda.empty_cache()
            record = {"protocol_id": m["protocol_id"], "fingerprint": m["fingerprint"],
                      "model": a.model, "case_id": case_id, "created_at_utc": utc_now(),
                      "source_cluster": row.get("source_cluster"),
                      "content_seed": content_seed,
                      "paired_source_cache_exact": True, "arms": arm_results,
                      "private_evidence_contains_token_ids": True,
                      "gpu_before": before_case, "gpu_after": gpu_snapshot(a.physical_gpu),
                      "passed": True if is_control else None, "is_control": is_control}
            validate_saved_case(record, row, a.model, m["fingerprint"], is_control)
            create_json(destination, record)
            print({"model": a.model, "case": case_id, "control": is_control,
                   "elapsed_seconds": round(time.monotonic()-started, 1)}, flush=True)
            del span_ids, corpus_ids, old_source, source
            gc.collect()
            torch.cuda.empty_cache()
    FAILURE_CONTEXT["phase"] = "completion"
    receipts = [{"path": f"cases/{r['sample']['sample_id']}.json",
                 "sha256": file_hash(a.output / "cases" / f"{r['sample']['sample_id']}.json")}
                for r in plan["formal"]]
    create_json(a.output / "completion.json", {"fingerprint": m["fingerprint"],
                "model": a.model, "case_count": 90, "controls_sha256": file_hash(controls_path),
                "cases": receipts, "created_at_utc": utc_now(), "gpu_after": gpu_snapshot(a.physical_gpu)})


if __name__ == "__main__":
    try:
        main()
    except BaseException as error:
        if not (isinstance(error, SystemExit) and error.code == 0):
            try:
                record_failure(error)
            except Exception as receipt_error:
                print(f"Could not persist failure receipt: {receipt_error}", file=sys.stderr)
        raise
