from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch


ROOT = Path(__file__).resolve().parents[2]


def import_path(name: str, relative: str):
    path = ROOT / relative
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


runner = import_path("a11_runner_test", "experiments/pie_dual_contract/run.py")
analyzer = import_path("a11_analyzer_test", "experiments/pie_dual_contract/analyze.py")
preparer = import_path(
    "a11_preparer_test", "experiments/pie_dual_contract/prepare_manifest.py"
)


def fake_cache(length: int, layers: int = 2):
    return tuple(
        (
            torch.arange(2 * length * 3, dtype=torch.float32).reshape(1, 2, length, 3)
            + layer * 1000,
            torch.arange(2 * length * 3, dtype=torch.float32).reshape(1, 2, length, 3)
            + layer * 2000,
        )
        for layer in range(layers)
    )


def test_cache_prefix_is_a_read_only_view_and_length_checked() -> None:
    cache = fake_cache(7)
    sliced = runner.prefix_cache_view(cache, 4)
    assert runner.cache_length(sliced) == 4
    assert (
        sliced[0][0].untyped_storage().data_ptr()
        == cache[0][0].untyped_storage().data_ptr()
    )
    with pytest.raises(ValueError):
        runner.prefix_cache_view(cache, 8)
    with pytest.raises(ValueError):
        runner.prefix_cache_view(cache, True)


def test_endpoint_exactness_checks_logits_and_every_cache_tensor() -> None:
    left = runner.Endpoint(torch.tensor([[1.0, 2.0]]), fake_cache(3))
    right = runner.Endpoint(torch.tensor([[1.0, 2.0]]), fake_cache(3))
    assert runner.endpoints_exact(left, right)
    changed = list(fake_cache(3))
    changed[1] = (changed[1][0].clone(), changed[1][1].clone())
    changed[1][1][..., -1, -1] += 1
    assert not runner.endpoints_exact(
        left, runner.Endpoint(left.logits, tuple(changed))
    )


def test_v1_control_stop_provenance_is_hash_bound() -> None:
    if not (ROOT / "results/a11/pie_dual_contract_v1/manifest.json").is_file():
        pytest.skip("stopped A11 v1 payload is not part of the public release")
    old_manifest, receipts = preparer.validate_v1_provenance(
        ROOT / "results/a11/pie_dual_contract_v1/manifest.json",
        ROOT / "results/a11/pie_dual_contract_v1/raw/controls.json",
    )
    assert old_manifest["protocol_id"] == "a11-pie-dual-contract-v1.0"
    assert receipts == {
        "manifest_sha256": preparer.V1_MANIFEST_SHA256,
        "controls_sha256": preparer.V1_CONTROLS_SHA256,
    }


def test_closed_loop_horizon_semantics() -> None:
    pf = list(range(64))
    same = runner.closed_loop_summary(pf, list(pf))
    assert same["first_mismatch"] is None
    assert all(same["em"].values())
    candidate = list(pf)
    candidate[4] = 999
    mismatch = runner.closed_loop_summary(pf, candidate)
    assert mismatch["first_mismatch"] == 5
    assert mismatch["em"]["4"] is True
    assert mismatch["em"]["16"] is False
    assert mismatch["reference_tokens_sha256"] == runner.token_sha256(pf)
    assert mismatch["candidate_tokens_sha256"] == runner.token_sha256(candidate)


def test_quality_anchor_dispatch_is_path_specific(monkeypatch) -> None:
    sentinel = runner.Endpoint(torch.tensor([[1.0]]), fake_cache(8))
    calls = []

    def author(*args, **kwargs):
        calls.append("author")
        return sentinel

    def split(*args, **kwargs):
        calls.append("split")
        return sentinel

    def suffix(*args, **kwargs):
        calls.append(("suffix", args[-1]))
        return sentinel

    monkeypatch.setattr(runner, "endpoint_from_recompute_positions", author)
    monkeypatch.setattr(runner, "endpoint_pf_split", split)
    monkeypatch.setattr(runner, "endpoint_pf_suffix_schedule", suffix)
    input_ids = torch.zeros((1, 100), dtype=torch.long)
    common = {
        "model": object(),
        "input_ids": input_ids,
        "old_cache": fake_cache(80),
        "delete_start": 20,
        "delete_end": 50,
        "one_chunk_pf": sentinel,
    }
    assert runner.quality_anchor("pie_released", **common)[0] == (
        "recipient_gold_author_boundary"
    )
    assert runner.quality_anchor("pie_b1", **common)[0] == (
        "recipient_gold_standard_boundary"
    )
    assert runner.quality_anchor("suffix30", **common)[0] == (
        "recipient_gold_suffix30_schedule"
    )
    assert calls == ["author", "split", ("suffix", 15)]


def test_closed_loop_validator_rejects_hash_or_internal_drift() -> None:
    reference = list(range(64))
    candidate = list(reference)
    payload = runner.closed_loop_summary(reference, candidate)
    reference_hash = runner.token_sha256(reference)
    candidate_hash = runner.token_sha256(candidate)
    assert analyzer.valid_closed_loop_payload(payload, reference_hash, candidate_hash)
    wrong_hash = dict(payload, candidate_tokens_sha256="wrong")
    assert not analyzer.valid_closed_loop_payload(
        wrong_hash, reference_hash, candidate_hash
    )
    wrong_first = dict(payload, first_mismatch=1)
    assert not analyzer.valid_closed_loop_payload(
        wrong_first, reference_hash, candidate_hash
    )


@pytest.mark.parametrize(
    "paths,expected_first",
    [
        (("pf", "pie_released", "pie_b1"), 180),
        (("pf", "suffix30"), 270),
    ],
)
def test_timing_order_is_exactly_balanced_for_180_cases(
    paths: tuple[str, ...], expected_first: int
) -> None:
    first_counts = {path: 0 for path in paths}
    position_counts = {path: [0] * len(paths) for path in paths}
    for ordinal in range(preparer.FORMAL_CASES):
        orders = preparer.timing_orders(ordinal, paths)
        assert len(orders) == preparer.TIMING_REPEATS
        for order in orders:
            first_counts[order[0]] += 1
            assert sorted(order) == sorted(paths)
            for position, path in enumerate(order):
                position_counts[path][position] += 1
    assert first_counts == {path: expected_first for path in paths}
    if len(paths) == 3:
        assert all(counts == [180, 180, 180] for counts in position_counts.values())


def test_task_completion_horizon_has_h_minus_one_continuation_forwards() -> None:
    assert {
        h: runner.continuation_forwards_for_completion(h) for h in runner.HORIZONS
    } == {1: 0, 4: 3, 16: 15, 64: 63}
    with pytest.raises(ValueError):
        runner.continuation_forwards_for_completion(0)


def test_timed_generation_records_events_before_the_hth_advance(monkeypatch) -> None:
    advance_count = 0

    class FakeEvent:
        def __init__(self, *args, **kwargs) -> None:
            self.advances_at_record = None

        def record(self) -> None:
            self.advances_at_record = advance_count

    def fake_advance(model, token_id, cache):
        nonlocal advance_count
        advance_count += 1
        return runner.Endpoint(torch.tensor([[1.0, 0.0]]), ())

    monkeypatch.setattr(runner.torch.cuda, "Event", FakeEvent)
    monkeypatch.setattr(runner, "advance", fake_advance)
    tokens, events = runner.timed_greedy_tokens(
        object(), runner.Endpoint(torch.tensor([[1.0, 0.0]]), ())
    )
    assert len(tokens) == 64
    assert {horizon: event.advances_at_record for horizon, event in events.items()} == {
        1: 0,
        4: 3,
        16: 15,
        64: 63,
    }
    assert advance_count == 63


def test_simultaneous_bounds_are_at_least_as_conservative_as_points() -> None:
    arrays = {
        "a": np.asarray([0.0, 1.0, 2.0, 3.0]),
        "b": np.asarray([1.0, 1.5, 2.5, 4.0]),
    }
    indices = analyzer.bootstrap_indices(4, 2000, 7)
    upper = analyzer.simultaneous_bounds(arrays, indices, side="upper")
    lower = analyzer.simultaneous_bounds(arrays, indices, side="lower")
    for name, values in arrays.items():
        assert upper[name] >= values.mean()
        assert lower[name] <= values.mean()


def test_token_hash_is_width_delimited() -> None:
    assert runner.token_sha256([1, 2, 3]) == preparer.token_sha256([1, 2, 3])
    assert runner.token_sha256([1, 2, 3]) != runner.token_sha256([1, 515])


def analysis_case(path: str, pf_task: float, candidate_task: float) -> dict:
    timing = []
    for repeat in range(3):
        for name, value in (("pf", pf_task), (path, candidate_task)):
            timing.append(
                {
                    "path": name,
                    **{
                        f"task_h{h}_cuda_ms": value + 0.01 * repeat
                        for h in analyzer.HORIZONS
                    },
                }
            )
    aligned = {
        "steps": [
            {
                "top1_agreement": True,
                "kl_reference_to_candidate": 0.0,
                "js": 0.0,
                "total_variation": 0.0,
            }
            for _ in range(64)
        ]
    }
    return {"timing": timing, "quality": {"paths": {path: {"aligned": aligned}}}}


def test_candidate_latency_uses_the_pf_from_the_same_stage() -> None:
    stage2 = [analysis_case("pie_b1", 100.0, 90.0)]
    stage3 = [analysis_case("suffix30", 10.0, 9.0)]
    _, latency = analyzer.build_candidate_families(
        {"pie_b1": stage2, "suffix30": stage3}
    )
    assert latency["pie_b1_h64"].tolist() == pytest.approx([10.0])
    assert latency["suffix30_h64"].tolist() == pytest.approx([1.0])
    assert set(latency) == {
        f"{path}_h{h}" for path in ("pie_b1", "suffix30") for h in analyzer.HORIZONS
    }


def test_final_analysis_rejects_cross_stage_case_mismatch() -> None:
    with pytest.raises(RuntimeError, match="identity mismatch"):
        analyzer.final_analysis(
            [
                {
                    "formal_ordinal": 0,
                    "dataset_index": 1,
                    "case_fingerprint": "left",
                }
            ],
            [
                {
                    "formal_ordinal": 0,
                    "dataset_index": 2,
                    "case_fingerprint": "right",
                }
            ],
            {},
        )


def full_quality(path: str, top1: bool = True) -> dict:
    equal = [top1] * 64
    anchor_name = {
        "pie_released": "recipient_gold_author_boundary",
        "pie_b1": "recipient_gold_standard_boundary",
        "suffix30": "recipient_gold_suffix30_schedule",
    }[path]
    return {
        "original_line": {"em": top1, "edit_similarity": 100.0 if top1 else 0.0},
        "quality_anchor": {
            "name": anchor_name,
            "generated_tokens_sha256": "anchor-hash",
        },
        "aligned": {
            "reference_trajectory_sha256": "anchor-hash",
            "steps": [
                {
                    "step": step,
                    "top1_agreement": top1,
                    "kl_reference_to_candidate": 0.0 if top1 else 1.0,
                    "js": 0.0 if top1 else 0.1,
                    "total_variation": 0.0 if top1 else 0.2,
                }
                for step in range(1, 65)
            ],
        },
        "closed_loop": {
            "em": {str(h): all(equal[:h]) for h in analyzer.HORIZONS},
            "equal_by_step": equal,
            "first_mismatch": None if top1 else 1,
        },
        "anchor_vs_one_chunk_pf": {
            "immediate": {
                "top1_agreement": True,
                "kl_reference_to_candidate": 0.0,
                "js": 0.0,
                "total_variation": 0.0,
            },
            "closed_loop": {
                "em": {str(h): True for h in analyzer.HORIZONS},
                "equal_by_step": [True] * 64,
                "first_mismatch": None,
            },
        },
    }


def full_case(*, stage: str, ordinal: int, candidate_paths: tuple[str, ...]) -> dict:
    paths = ("pf", *candidate_paths)
    timing = []
    for repeat in range(3):
        for path_index, path in enumerate(paths):
            base = 10.0 - path_index
            timing.append(
                {
                    "path": path,
                    "update_cuda_ms": base,
                    "endpoint_cuda_ms": base + 1.0,
                    **{f"task_h{h}_cuda_ms": base + 1.0 + h for h in analyzer.HORIZONS},
                }
            )
    quality = {
        "pf": {
            "original_line": {"em": True, "edit_similarity": 100.0},
        }
    }
    quality.update({path: full_quality(path) for path in candidate_paths})
    return {
        "stage": stage,
        "formal_ordinal": ordinal,
        "dataset_index": 100 + ordinal,
        "case_fingerprint": f"case-{ordinal}",
        "prompt_length": 8000,
        "inserted_length": 20,
        "unchanged_suffix_length": 1000,
        "timing": timing,
        "quality": {"paths": quality},
    }


def test_analysis_outputs_are_json_serializable_and_stage_local() -> None:
    manifest = {
        "run_fingerprint": "run",
        "execution": {"bootstrap_resamples": 100, "analysis_seed": 7},
    }
    stage2 = [
        full_case(
            stage="stage2",
            ordinal=ordinal,
            candidate_paths=("pie_released", "pie_b1"),
        )
        for ordinal in range(4)
    ]
    suffix = [
        full_case(stage="suffix30", ordinal=ordinal, candidate_paths=("suffix30",))
        for ordinal in range(4)
    ]
    stage2_result, gate, rows = analyzer.stage2_analysis(stage2, manifest)
    final_result = analyzer.final_analysis(stage2, suffix, manifest)
    json.dumps({"stage2": stage2_result, "gate": gate, "rows": rows})
    json.dumps(final_result)
    assert set(final_result["paths"]) == {
        "pie_released",
        "pie_b1",
        "suffix30",
    }


def test_final_analysis_rejects_cross_stage_pf_drift() -> None:
    manifest = {
        "run_fingerprint": "run",
        "execution": {"bootstrap_resamples": 20, "analysis_seed": 7},
    }
    stage2 = [
        full_case(
            stage="stage2",
            ordinal=0,
            candidate_paths=("pie_released", "pie_b1"),
        )
    ]
    suffix = [full_case(stage="suffix30", ordinal=0, candidate_paths=("suffix30",))]
    suffix[0]["quality"]["paths"]["pf"]["original_line"]["em"] = False
    with pytest.raises(RuntimeError, match="PF control mismatch"):
        analyzer.final_analysis(stage2, suffix, manifest)
