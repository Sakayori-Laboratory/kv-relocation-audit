#!/usr/bin/env python3
"""E0 correctness artifact for Prompt Lookup and reference-verified replay.

This is intentionally a short semantic test, not a performance benchmark.  It
compares ordinary greedy generation, Hugging Face's official Prompt Lookup
Decoding path, and this repository's auditable strict-greedy verifier.  A gold
reference exercises full draft acceptance; a one-token-corrupted reference
exercises rejection and target correction while preserving the final output.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import transformers
import yaml
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.generation.candidate_generator import PromptLookupCandidateGenerator


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from direct_kv.verified_replay import (  # noqa: E402
    DraftProposal,
    VerifiedDecodeResult,
    greedy_verified_decode,
    make_prompt_lookup_proposer,
    make_reference_proposer,
)


PINNED_TRANSFORMERS_VERSION = "5.14.1"
PROMPT_TEXT = (
    "Continue the exact token pattern without explanation:\n"
    "alpha beta gamma delta alpha beta gamma delta alpha beta gamma"
)


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def eos_ids_from_model(model: Any) -> tuple[int, ...]:
    value = model.generation_config.eos_token_id
    if value is None:
        return ()
    if isinstance(value, int):
        return (value,)
    return tuple(int(token) for token in value)


def last_logit_kwargs(model: Any, count: int) -> dict[str, int]:
    parameters = inspect.signature(type(model).forward).parameters
    if "logits_to_keep" in parameters:
        return {"logits_to_keep": count}
    if "num_logits_to_keep" in parameters:
        return {"num_logits_to_keep": count}
    return {}


def make_hf_target_predictor(model: Any, device: torch.device):
    """Return all draft-position greedy predictions plus the target bonus."""

    def predict(prefix: tuple[int, ...], draft: tuple[int, ...]) -> tuple[int, ...]:
        combined = torch.tensor([prefix + draft], device=device, dtype=torch.long)
        required = len(draft) + 1
        with torch.inference_mode():
            output = model(
                input_ids=combined,
                use_cache=False,
                **last_logit_kwargs(model, required),
            )
        logits = output.logits
        if logits.shape[1] != required:
            logits = logits[:, -required:, :]
        if logits.shape[1] != required:
            raise AssertionError(
                f"target returned {logits.shape[1]} logit positions, expected {required}"
            )
        predictions = logits.float().argmax(dim=-1)[0].cpu().tolist()
        return tuple(int(token) for token in predictions)

    return predict


def result_payload(
    result: VerifiedDecodeResult,
    *,
    prompt_length: int,
    tokenizer: Any,
) -> dict[str, Any]:
    output = result.output_ids
    generated = output[prompt_length:]
    return {
        "output_token_ids": list(output),
        "generated_token_ids": list(generated),
        "generated_text": tokenizer.decode(generated, skip_special_tokens=False),
        "telemetry": result.telemetry(),
        "rounds": [round_.to_dict() for round_ in result.rounds],
    }


def first_hf_prompt_lookup_proposal(
    prompt_ids: torch.Tensor,
    *,
    eos_ids: tuple[int, ...],
    max_candidate_tokens: int,
    max_ngram: int,
    max_length: int,
) -> tuple[int, ...]:
    eos_tensor = (
        torch.tensor(eos_ids, device=prompt_ids.device, dtype=torch.long)
        if eos_ids
        else None
    )
    generator = PromptLookupCandidateGenerator(
        eos_token_id=eos_tensor,
        num_output_tokens=max_candidate_tokens,
        max_matching_ngram_size=max_ngram,
        max_length=max_length,
    )
    candidate_ids, _ = generator.get_candidates(prompt_ids)
    return tuple(
        int(token)
        for token in candidate_ids[0, prompt_ids.shape[1] :].detach().cpu().tolist()
    )


def corrupt_one_token(
    token_ids: tuple[int, ...],
    *,
    vocab_size: int,
    forbidden: set[int],
) -> tuple[tuple[int, ...], int]:
    if not token_ids:
        raise ValueError("cannot corrupt an empty continuation")
    index = min(2, len(token_ids) - 1)
    replacement = (token_ids[index] + 1) % vocab_size
    while replacement == token_ids[index] or replacement in forbidden:
        replacement = (replacement + 1) % vocab_size
    corrupted = list(token_ids)
    corrupted[index] = replacement
    return tuple(corrupted), index


def run(args: argparse.Namespace) -> None:
    if transformers.__version__ != PINNED_TRANSFORMERS_VERSION:
        raise RuntimeError(
            f"requires transformers=={PINNED_TRANSFORMERS_VERSION}, found "
            f"{transformers.__version__}"
        )
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is required for the pinned real-model artifact")

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model_path = args.model_root / str(config["model_revision"])
    device = torch.device(str(config["runtime_device_with_cuda_visible_devices"]))
    torch.cuda.set_device(device)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=bool(config["trust_remote_code"]),
    )
    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        local_files_only=True,
        trust_remote_code=bool(config["trust_remote_code"]),
        dtype=torch.bfloat16,
        attn_implementation="eager",
    ).to(device)
    model.eval()

    prompt = tokenizer(
        PROMPT_TEXT,
        return_tensors="pt",
        add_special_tokens=False,
    ).input_ids.to(device)
    prompt_tuple = tuple(int(token) for token in prompt[0].cpu().tolist())
    eos_ids = eos_ids_from_model(model)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id

    generation_kwargs = {
        "max_new_tokens": args.max_new_tokens,
        "do_sample": False,
        "use_cache": True,
        "pad_token_id": pad_id,
    }
    with torch.inference_mode():
        standard_tensor = model.generate(prompt, **generation_kwargs)
        hf_pld_tensor = model.generate(
            prompt,
            prompt_lookup_num_tokens=args.max_candidate_tokens,
            max_matching_ngram_size=args.max_ngram,
            **generation_kwargs,
        )
    standard = tuple(int(token) for token in standard_tensor[0].cpu().tolist())
    hf_pld = tuple(int(token) for token in hf_pld_tensor[0].cpu().tolist())

    target_predictor = make_hf_target_predictor(model, device)
    no_draft = greedy_verified_decode(
        prompt_tuple,
        max_new_tokens=args.max_new_tokens,
        proposer=lambda _: None,
        target_predictor=target_predictor,
        eos_token_ids=eos_ids,
    )
    prompt_lookup = greedy_verified_decode(
        prompt_tuple,
        max_new_tokens=args.max_new_tokens,
        proposer=make_prompt_lookup_proposer(
            max_matching_ngram_size=args.max_ngram,
            max_candidate_tokens=args.max_candidate_tokens,
            eos_token_ids=eos_ids,
        ),
        target_predictor=target_predictor,
        eos_token_ids=eos_ids,
    )

    standard_new = standard[len(prompt_tuple) :]
    anchor_size = min(args.max_ngram, len(prompt_tuple))
    reference_gold_ids = prompt_tuple[-anchor_size:] + standard_new
    reference_gold = greedy_verified_decode(
        prompt_tuple,
        max_new_tokens=args.max_new_tokens,
        proposer=make_reference_proposer(
            reference_gold_ids,
            max_matching_ngram_size=args.max_ngram,
            max_candidate_tokens=args.max_candidate_tokens,
            eos_token_ids=eos_ids,
        ),
        target_predictor=target_predictor,
        eos_token_ids=eos_ids,
    )

    corrupted_new, corruption_index = corrupt_one_token(
        standard_new,
        vocab_size=int(model.config.vocab_size),
        forbidden=set(eos_ids),
    )
    reference_corrupt_ids = prompt_tuple[-anchor_size:] + corrupted_new
    reference_corrupt = greedy_verified_decode(
        prompt_tuple,
        max_new_tokens=args.max_new_tokens,
        proposer=make_reference_proposer(
            reference_corrupt_ids,
            max_matching_ngram_size=args.max_ngram,
            max_candidate_tokens=args.max_candidate_tokens,
            eos_token_ids=eos_ids,
        ),
        target_predictor=target_predictor,
        eos_token_ids=eos_ids,
    )

    our_initial = make_prompt_lookup_proposer(
        max_matching_ngram_size=args.max_ngram,
        max_candidate_tokens=args.max_candidate_tokens,
        eos_token_ids=eos_ids,
    )(prompt_tuple)
    hf_initial = first_hf_prompt_lookup_proposal(
        prompt,
        eos_ids=eos_ids,
        max_candidate_tokens=args.max_candidate_tokens,
        max_ngram=args.max_ngram,
        max_length=len(prompt_tuple) + args.max_new_tokens,
    )
    our_initial_ids = our_initial.token_ids if our_initial is not None else ()

    equivalence = {
        "hf_prompt_lookup_equals_standard_greedy": hf_pld == standard,
        "strict_no_draft_equals_standard_greedy": no_draft.output_ids == standard,
        "strict_prompt_lookup_equals_standard_greedy": prompt_lookup.output_ids
        == standard,
        "strict_gold_reference_equals_standard_greedy": reference_gold.output_ids
        == standard,
        "strict_corrupt_reference_equals_standard_greedy": reference_corrupt.output_ids
        == standard,
        "our_initial_prompt_proposal_equals_hf": our_initial_ids == hf_initial,
        "corrupt_reference_exercised_rejection": reference_corrupt.rejected_draft_tokens
        > 0,
    }
    passed = all(equivalence.values())
    payload = {
        "schema_version": 1,
        "experiment": "E0_verified_replay_correctness",
        "status": "pass" if passed else "fail",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "semantic_contract": (
            "deterministic greedy equivalence through target verification; no stochastic distribution claim"
        ),
        "model": {
            "model_id": config["model_id"],
            "model_revision": config["model_revision"],
            "dtype": str(next(model.parameters()).dtype),
            "attention_implementation": str(model.config._attn_implementation),
            "transformers_version": transformers.__version__,
            "torch_version": torch.__version__,
            "gpu": torch.cuda.get_device_name(device),
        },
        "parameters": {
            "seed": args.seed,
            "max_new_tokens": args.max_new_tokens,
            "max_candidate_tokens": args.max_candidate_tokens,
            "max_matching_ngram_size": args.max_ngram,
        },
        "prompt": {
            "text": PROMPT_TEXT,
            "token_ids": list(prompt_tuple),
            "token_count": len(prompt_tuple),
        },
        "equivalence": equivalence,
        "standard_greedy": {
            "output_token_ids": list(standard),
            "generated_token_ids": list(standard_new),
            "generated_text": tokenizer.decode(
                standard_new, skip_special_tokens=False
            ),
        },
        "hf_official_prompt_lookup": {
            "output_token_ids": list(hf_pld),
            "initial_candidate_token_ids": list(hf_initial),
            "acceptance_telemetry_available_from_public_generate_output": False,
        },
        "strict_no_draft": result_payload(
            no_draft, prompt_length=len(prompt_tuple), tokenizer=tokenizer
        ),
        "strict_prompt_lookup": result_payload(
            prompt_lookup, prompt_length=len(prompt_tuple), tokenizer=tokenizer
        ),
        "strict_gold_reference": {
            "reference_token_ids": list(reference_gold_ids),
            **result_payload(
                reference_gold, prompt_length=len(prompt_tuple), tokenizer=tokenizer
            ),
        },
        "strict_corrupt_reference": {
            "reference_token_ids": list(reference_corrupt_ids),
            "corrupted_generated_index": corruption_index,
            "gold_token_id": standard_new[corruption_index],
            "corrupt_token_id": corrupted_new[corruption_index],
            **result_payload(
                reference_corrupt,
                prompt_length=len(prompt_tuple),
                tokenizer=tokenizer,
            ),
        },
        "initial_proposal_comparison": {
            "ours": asdict(our_initial) if isinstance(our_initial, DraftProposal) else None,
            "hf_candidate_token_ids": list(hf_initial),
        },
        "source_hashes": {
            "experiment": file_sha256(Path(__file__).resolve()),
            "verified_replay_module": file_sha256(
                PROJECT_ROOT / "src/direct_kv/verified_replay.py"
            ),
            "model_config": file_sha256(args.config),
        },
        "notes": [
            "The reference built from gold tokens is an oracle correctness control, not a deployable retrieval claim.",
            "The corrupted reference proves that a wrong draft is rejected and corrected by the target.",
            "Copied/reference tokens are not accepted unconditionally.",
            "This experiment does not benchmark assisted-decoding speed.",
        ],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"output": str(args.output), "status": payload["status"]}))
    if not passed:
        raise AssertionError(f"verified replay correctness failed: {equivalence}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs/models/qwen2.5-1.5b-base.yaml",
    )
    parser.add_argument(
        "--model-root",
        type=Path,
        default=PROJECT_ROOT / "artifacts/models/qwen2.5-1.5b-base",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT
        / "results/raw/remote/e0/verified_replay_correctness.json",
    )
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--max-candidate-tokens", type=int, default=6)
    parser.add_argument("--max-ngram", type=int, default=4)
    parser.add_argument("--seed", type=int, default=20260720)
    args = parser.parse_args()
    if min(
        args.max_new_tokens,
        args.max_candidate_tokens,
        args.max_ngram,
    ) <= 0:
        parser.error("token and n-gram counts must be positive")
    return args


if __name__ == "__main__":
    run(parse_args())
