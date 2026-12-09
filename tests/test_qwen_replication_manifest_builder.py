from __future__ import annotations

from direct_kv.public_protocols import canonicalized_sha256_file

import copy
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import prepare_qwen_replication_wikitext as qwen_data  # noqa: E402


def _freeze_synthetic_stream(monkeypatch: pytest.MonkeyPatch) -> list[int]:
    stream = [index % 31_337 for index in range(120_000)]
    monkeypatch.setattr(qwen_data, "EXPECTED_TOKEN_STREAM_LENGTH", len(stream))
    monkeypatch.setattr(
        qwen_data,
        "EXPECTED_TOKEN_STREAM_SHA256",
        qwen_data.token_hash(stream),
    )
    return stream


def test_tokenizer_identity_is_elementwise_not_digest_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream = [17, 18, 19, 20]
    monkeypatch.setattr(qwen_data, "EXPECTED_TOKEN_STREAM_LENGTH", len(stream))
    monkeypatch.setattr(
        qwen_data,
        "EXPECTED_TOKEN_STREAM_SHA256",
        qwen_data.token_hash(stream),
    )

    normalized, comparison = qwen_data.require_identical_token_streams(
        {"qwen-1p5b": stream, "qwen-7b": tuple(stream)}
    )
    assert normalized == stream
    assert comparison["elementwise_equal"] is True
    assert comparison["compared_elements"] == 4
    assert comparison["first_mismatch_index"] is None

    with pytest.raises(RuntimeError, match="first differ at index 2"):
        qwen_data.require_identical_token_streams(
            {"qwen-1p5b": stream, "qwen-7b": [17, 18, 91, 20]}
        )
    with pytest.raises(RuntimeError, match="lengths differ"):
        qwen_data.require_identical_token_streams(
            {"qwen-1p5b": stream, "qwen-7b": stream[:-1]}
        )


def test_manifest_is_balanced_primary_only_and_hash_bound(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream = _freeze_synthetic_stream(monkeypatch)
    manifest = qwen_data.build_sample_manifest(
        stream,
        dataset_evidence={"revision": "unit-test-dataset"},
        tokenizer_identity_reference={
            "path": "results/environment/remote/unit-tokenizers.json",
            "file_sha256": "1" * 64,
            "canonical_payload_sha256": "2" * 64,
        },
        builder_sha256="3" * 64,
        e4_builder_sha256="4" * 64,
    )
    qwen_data.validate_sample_manifest(manifest)

    samples = manifest["samples"]
    assert len(samples) == 90
    assert [sample["global_index"] for sample in samples] == list(range(90))
    assert [sample["content_seed"] for sample in samples[:30]] == [11] * 30
    assert [sample["content_seed"] for sample in samples[30:60]] == [23] * 30
    assert [sample["content_seed"] for sample in samples[60:]] == [47] * 30
    assert len({sample["sample_id"] for sample in samples}) == 90
    assert all(set(sample["regimes"]) == {qwen_data.REGIME_NAME} for sample in samples)
    assert all(
        sample["regimes"][qwen_data.REGIME_NAME]["maximum_consumed_position_id_with_B"]
        == 2_623
        for sample in samples
    )
    assert manifest["warmup"]["sample_id"] == "qwen25-wt2-warmup-g090"
    assert manifest["privacy_and_license"]["contains_token_id_arrays"] is False
    assert manifest["privacy_and_license"]["contains_decoded_text"] is False


def test_manifest_validation_rejects_rehashed_coordinate_tampering(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    stream = _freeze_synthetic_stream(monkeypatch)
    manifest = qwen_data.build_sample_manifest(
        stream,
        dataset_evidence={"revision": "unit-test-dataset"},
        tokenizer_identity_reference={"path": "unit", "file_sha256": "1" * 64},
        builder_sha256="2" * 64,
        e4_builder_sha256="3" * 64,
    )
    tampered = copy.deepcopy(manifest)
    tampered["samples"][0]["regimes"][qwen_data.REGIME_NAME]["target_span_start"] = (
        2_047
    )
    tampered.pop("canonical_payload_sha256_without_this_field")
    tampered = qwen_data._with_canonical_hash(tampered)
    with pytest.raises(RuntimeError, match="frozen regime coordinates"):
        qwen_data.validate_sample_manifest(tampered)


def test_atomic_create_refuses_overwrite() -> None:
    output = PROJECT_ROOT / "results" / "e5b" / "unit-test-immutable.json"
    try:
        qwen_data.atomic_create_bytes(output, b"first\n")
        assert output.read_bytes() == b"first\n"
        with pytest.raises(FileExistsError):
            qwen_data.atomic_create_bytes(output, b"second\n")
        assert output.read_bytes() == b"first\n"
    finally:
        output.unlink(missing_ok=True)


def test_frozen_protocol_hash_matches_file() -> None:
    assert canonicalized_sha256_file(qwen_data.PROTOCOL_PATH) == qwen_data.PROTOCOL_SHA256
