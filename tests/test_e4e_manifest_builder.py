from __future__ import annotations

import hashlib
import subprocess
import sys
from pathlib import Path

import pytest


PROJECT_ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(PROJECT_ROOT / "scripts"))

import prepare_e4e_code_diff as e4e_builder  # noqa: E402

from prepare_e4e_code_diff import (  # noqa: E402
    ALLOWED_CANDIDATE_REJECTION_REASONS,
    B_TOKENS,
    DEFAULT_OUTPUT,
    EXPECTED_ELIGIBLE_POOL_COUNTS,
    EXPECTED_SELECTED_IDENTITY_SHA256,
    L_TOKENS,
    REPOSITORIES,
    CandidateReject,
    _encode_with_offsets,
    _first_hunk,
    _longest_common_token_prefix,
    _modified_paths,
    _overlaps,
    _partition,
    _controlled_git_env,
    build_candidate,
    candidate_rejection_counter_key,
    canonical_sha256,
    require_exact_output_path,
    require_isolated_checkout,
    require_exact_history,
    require_expected_feasibility,
    require_valid_repository_pins,
    select_candidates,
    selection_score,
)


class CharacterTokenizer:
    all_special_ids = [0]
    is_fast = True

    @staticmethod
    def encode(text: str, *, add_special_tokens: bool) -> list[int]:
        assert add_special_tokens is False
        return [ord(character) + 1 for character in text]

    def __call__(
        self,
        text: str,
        *,
        add_special_tokens: bool,
        return_attention_mask: bool,
        return_offsets_mapping: bool,
    ) -> dict:
        assert add_special_tokens is False
        assert return_attention_mask is False
        assert return_offsets_mapping is True
        return {
            "input_ids": self.encode(text, add_special_tokens=False),
            "offset_mapping": [(index, index + 1) for index in range(len(text))],
        }


class InvalidOffsetTokenizer(CharacterTokenizer):
    def __call__(self, text: str, **kwargs) -> dict:
        payload = super().__call__(text, **kwargs)
        payload["offset_mapping"][1] = (1, 1)
        return payload


def _git(repo: Path, *args: str) -> str:
    return subprocess.run(
        ["git", "-C", str(repo), *args],
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()


def _clean_test_repo(tmp_path: Path) -> tuple[Path, str]:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "public@invalid")
    (repo / "tracked.py").write_text("value = 1\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial")
    return repo, _git(repo, "rev-parse", "HEAD")


def test_git_environment_strips_inherited_command_line_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GIT_CONFIG_COUNT", "1")
    monkeypatch.setenv("GIT_CONFIG_KEY_0", "diff.algorithm")
    monkeypatch.setenv("GIT_CONFIG_VALUE_0", "patience")
    monkeypatch.setenv("GIT_CONFIG_PARAMETERS", "'diff.external=unsafe'")
    monkeypatch.setenv("GIT_DIR", "/tmp/not-the-frozen-repository")

    controlled = _controlled_git_env()

    for name in (
        "GIT_CONFIG_COUNT",
        "GIT_CONFIG_KEY_0",
        "GIT_CONFIG_VALUE_0",
        "GIT_CONFIG_PARAMETERS",
        "GIT_DIR",
    ):
        assert name not in controlled
    assert controlled["GIT_CONFIG_NOSYSTEM"] == "1"
    assert controlled["GIT_CONFIG_GLOBAL"] == "/dev/null"
    assert controlled["GIT_NO_REPLACE_OBJECTS"] == "1"


def test_git_commands_ignore_default_user_attributes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    repo, _ = _clean_test_repo(tmp_path)
    xdg = tmp_path / "xdg"
    (xdg / "git").mkdir(parents=True)
    (xdg / "git" / "attributes").write_text("*.py binary\n", encoding="utf-8")
    monkeypatch.setenv("XDG_CONFIG_HOME", str(xdg))

    observed = str(
        e4e_builder._git(  # pylint: disable=protected-access
            repo, ["check-attr", "binary", "--", "tracked.py"], text=True
        )
    ).strip()

    assert observed == "tracked.py: binary: unspecified"


def test_checkout_isolation_rejects_dirty_tree_and_info_attributes(
    tmp_path: Path,
) -> None:
    repo, pin = _clean_test_repo(tmp_path)
    assert require_isolated_checkout(repo, pin)["info_attributes_absent"] is True

    untracked_attributes = repo / ".gitattributes"
    untracked_attributes.write_text("*.py binary\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="tracked or untracked"):
        require_isolated_checkout(repo, pin)
    untracked_attributes.unlink()

    info_attributes = repo / ".git" / "info" / "attributes"
    info_attributes.write_text("*.py binary\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="info/attributes"):
        require_isolated_checkout(repo, pin)
    info_attributes.unlink()

    grafts = repo / ".git" / "info" / "grafts"
    grafts.write_text("\n", encoding="utf-8")
    with pytest.raises(RuntimeError, match="history overlays"):
        require_isolated_checkout(repo, pin)


def test_candidate_rejection_reasons_are_closed_and_never_echo_unknown_text() -> None:
    rejection = CandidateReject("non-utf8")
    assert rejection.reason in ALLOWED_CANDIDATE_REJECTION_REASONS
    assert candidate_rejection_counter_key(rejection) == "reject_non-utf8"
    private = "SECRET_SOURCE_FRAGMENT"
    with pytest.raises(RuntimeError, match="non-whitelisted") as captured:
        candidate_rejection_counter_key(ValueError(private))
    assert private not in str(captured.value)
    with pytest.raises(RuntimeError, match="unknown E4e"):
        CandidateReject(private)


def test_manifest_output_path_is_frozen_before_any_write(tmp_path: Path) -> None:
    expected = (PROJECT_ROOT / DEFAULT_OUTPUT).resolve()
    assert require_exact_output_path(expected) == expected
    outside = tmp_path / "sample_manifest.json"
    with pytest.raises(RuntimeError, match="frozen output path"):
        require_exact_output_path(outside)
    assert not outside.exists()


def test_exact_git_diff_path_and_first_hunk_parsing(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "public@invalid")
    path = repo / "src" / "pkg" / "module.py"
    path.parent.mkdir(parents=True)
    path.write_text("one\ntwo\nthree\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial")
    parent = _git(repo, "rev-parse", "HEAD")
    path.write_text("one\nchanged\nthree\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "change")
    child = _git(repo, "rev-parse", "HEAD")

    assert _modified_paths(repo, parent, child, "src/pkg") == ["src/pkg/module.py"]
    assert _first_hunk(repo, parent, child, "src/pkg/module.py") == {
        "old_start_line": 2,
        "old_line_count": 1,
        "new_start_line": 2,
        "new_line_count": 1,
        "hunk_ordinal": 1,
    }


def test_insertion_hunk_uses_git_zero_count_boundary(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "public@invalid")
    path = repo / "src" / "module.py"
    path.parent.mkdir()
    path.write_text("one\ntwo\nthree\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial")
    parent = _git(repo, "rev-parse", "HEAD")
    path.write_text("one\ntwo\ninserted\nthree\n", encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "insert")
    child = _git(repo, "rev-parse", "HEAD")

    hunk = _first_hunk(repo, parent, child, "src/module.py")
    assert hunk == {
        "old_start_line": 2,
        "old_line_count": 0,
        "new_start_line": 3,
        "new_line_count": 1,
        "hunk_ordinal": 1,
    }
    prefix, changed, suffix, begin, end = _partition("one\ntwo\nthree\n", 2, 0)
    assert (prefix, changed, suffix) == ("one\ntwo\n", "", "three\n")
    assert begin == end == len("one\ntwo\n")


def test_insertion_candidate_keeps_old_and_new_token_boundary_aligned() -> None:
    tokenizer = CharacterTokenizer()
    lines = [
        f"value_{index:04d} = {index:04d}  # unique padding padding\n"
        for index in range(100)
    ]
    inserted = "inserted_value = 'materially changed code path'\n"
    old_text = "".join(lines)
    new_text = "".join([*lines[:60], inserted, *lines[60:]])
    candidate = build_candidate(
        tokenizer=tokenizer,
        spec=REPOSITORIES[0],
        child="1" * 40,
        parent="2" * 40,
        path="src/flask/insertion.py",
        child_timestamp=123,
        old_blob_oid="3" * 40,
        old_bytes=old_text.encode(),
        old_mode="100644",
        new_blob_oid="4" * 40,
        new_bytes=new_text.encode(),
        new_mode="100644",
        hunk={
            "old_start_line": 60,
            "old_line_count": 0,
            "new_start_line": 61,
            "new_line_count": 1,
            "hunk_ordinal": 1,
        },
    )
    assert candidate["hunk"]["old_edit_start_char"] == len("".join(lines[:60]))
    assert (
        candidate["token_geometry"]["old_edit_start_token"]
        == candidate["token_geometry"]["new_edit_start_token"]
    )
    assert candidate["token_geometry"]["new_hunk_overlap_tokens_in_first_b"] >= 8
    assert candidate["checks"]["copied_span_equal"] is True


def test_first_hunk_is_stable_when_file_has_multiple_hunks(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init")
    _git(repo, "config", "user.name", "Test")
    _git(repo, "config", "user.email", "public@invalid")
    path = repo / "src" / "module.py"
    path.parent.mkdir()
    original = "".join(f"line_{index:03d}\n" for index in range(40))
    path.write_text(original, encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "initial")
    parent = _git(repo, "rev-parse", "HEAD")
    lines = original.splitlines(keepends=True)
    lines[4] = "first_change\n"
    lines[34] = "second_change\n"
    path.write_text("".join(lines), encoding="utf-8")
    _git(repo, "add", ".")
    _git(repo, "commit", "-m", "two hunks")
    child = _git(repo, "rev-parse", "HEAD")

    assert _first_hunk(repo, parent, child, "src/module.py") == {
        "old_start_line": 5,
        "old_line_count": 1,
        "new_start_line": 5,
        "new_line_count": 1,
        "hunk_ordinal": 1,
    }


def test_unicode_crlf_and_no_final_newline_offsets_are_byte_exact() -> None:
    tokenizer = CharacterTokenizer()
    lines = [
        f"value_{index:04d} = '雪_{index:04d}'  # padding padding\r\n"
        for index in range(100)
    ]
    lines[-1] = lines[-1].removesuffix("\r\n")
    old_text = "".join(lines)
    new_lines = list(lines)
    new_lines[60] = "value_0060 = '雪_changed_materially'\r\n"
    new_text = "".join(new_lines)
    candidate = build_candidate(
        tokenizer=tokenizer,
        spec=REPOSITORIES[0],
        child="1" * 40,
        parent="2" * 40,
        path="src/flask/unicode_module.py",
        child_timestamp=123,
        old_blob_oid="3" * 40,
        old_bytes=old_text.encode("utf-8"),
        old_mode="100644",
        new_blob_oid="4" * 40,
        new_bytes=new_text.encode("utf-8"),
        new_mode="100644",
        hunk={
            "old_start_line": 61,
            "old_line_count": 1,
            "new_start_line": 61,
            "new_line_count": 1,
            "hunk_ordinal": 1,
        },
    )
    hunk = candidate["hunk"]
    assert hunk["old_edit_start_char"] == len("".join(lines[:60]))
    assert hunk["old_edit_start_utf8_byte"] == len("".join(lines[:60]).encode("utf-8"))
    assert hunk["old_edit_start_utf8_byte"] > hunk["old_edit_start_char"]
    assert candidate["blobs"]["before"]["bytes"] == len(old_text.encode("utf-8"))
    assert not old_text.endswith("\n")


def test_exact_history_depth_is_not_relaxed() -> None:
    require_exact_history([f"{index:040x}" for index in range(500)], stratum="test")
    with pytest.raises(RuntimeError, match="exactly 500"):
        require_exact_history([f"{index:040x}" for index in range(499)], stratum="test")


def test_repository_pins_are_exact_protocol_revisions() -> None:
    require_valid_repository_pins()
    assert [spec.pin for spec in REPOSITORIES] == [
        "36e4a824f340fdee7ed50937ba8e7f6bc7d17f81",
        "f361ead047be5cb873174218582f7d8b9fcd9f49",
        "b5addb64f0161ff6bfe94c124ef76f6a1fba5254",
    ]
    assert all(len(spec.pin) == 40 for spec in REPOSITORIES)
    assert EXPECTED_ELIGIBLE_POOL_COUNTS == {
        "flask": 23,
        "requests": 18,
        "httpx": 88,
    }
    assert (
        EXPECTED_SELECTED_IDENTITY_SHA256
        == "0e1684df882fe9abc544d66f34f19ec743306410cf18165b4e9b915ca15c126c"
    )
    require_expected_feasibility(
        EXPECTED_ELIGIBLE_POOL_COUNTS, EXPECTED_SELECTED_IDENTITY_SHA256
    )
    with pytest.raises(RuntimeError, match="eligible pools"):
        require_expected_feasibility(
            {**EXPECTED_ELIGIBLE_POOL_COUNTS, "flask": 22},
            EXPECTED_SELECTED_IDENTITY_SHA256,
        )
    with pytest.raises(RuntimeError, match="selected identities"):
        require_expected_feasibility(EXPECTED_ELIGIBLE_POOL_COUNTS, "0" * 64)


def test_offset_and_token_divergence_helpers_fail_closed() -> None:
    tokenizer = CharacterTokenizer()
    ids, offsets = _encode_with_offsets(tokenizer, "alpha")
    assert ids == tokenizer.encode("alpha", add_special_tokens=False)
    assert offsets == [(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)]
    with pytest.raises(ValueError, match="invalid-full-file-offset"):
        _encode_with_offsets(InvalidOffsetTokenizer(), "alpha")
    assert _longest_common_token_prefix([1, 2, 3], [1, 2, 4]) == 2
    with pytest.raises(ValueError, match="no-token-level-divergence"):
        _longest_common_token_prefix([1, 2], [1, 2, 3])
    assert _overlaps((4, 7), 6, 10) is True
    assert _overlaps((4, 6), 6, 10) is False


def test_candidate_enforces_token_geometry_and_emits_hashes_not_text() -> None:
    tokenizer = CharacterTokenizer()
    lines = [
        f"value_{index:04d} = {index:04d}  # padding padding\n" for index in range(100)
    ]
    old_text = "".join(lines)
    new_lines = list(lines)
    new_lines[50] = "value_0050 = 'a materially revised implementation'\n"
    new_text = "".join(new_lines)
    spec = REPOSITORIES[0]
    candidate = build_candidate(
        tokenizer=tokenizer,
        spec=spec,
        child="1" * 40,
        parent="2" * 40,
        path="src/flask/module.py",
        child_timestamp=123,
        old_blob_oid="3" * 40,
        old_bytes=old_text.encode(),
        old_mode="100644",
        new_blob_oid="4" * 40,
        new_bytes=new_text.encode(),
        new_mode="100644",
        hunk={
            "old_start_line": 51,
            "old_line_count": 1,
            "new_start_line": 51,
            "new_line_count": 1,
            "hunk_ordinal": 1,
        },
    )
    assert candidate["token_geometry"]["l"] == L_TOKENS
    assert candidate["token_geometry"]["b"] == B_TOKENS
    assert candidate["token_geometry"]["new_hunk_overlap_tokens_in_first_b"] >= 8
    assert candidate["checks"]["copied_span_occurrences_in_prefix"] == 1
    assert candidate["candidate_record_sha256"] == canonical_sha256(
        {
            key: value
            for key, value in candidate.items()
            if key != "candidate_record_sha256"
        }
    )
    serialized = str(candidate)
    assert "materially revised implementation" not in serialized
    assert "token_ids" not in serialized


def _pool_candidate(repo: str, index: int) -> dict:
    identity = {
        "repo": repo,
        "child": hashlib.sha1(f"{repo}-child-{index}".encode()).hexdigest(),
        "parent": hashlib.sha1(f"{repo}-parent-{index}".encode()).hexdigest(),
        "path": f"root/module_{index // 4}.py",
        "hunk_ordinal": 1,
    }
    return {
        "identity": identity,
        "selection_score": selection_score(**identity),
        "token_hashes": {
            "A": hashlib.sha256(f"A-{repo}-{index}".encode()).hexdigest(),
            "B": hashlib.sha256(f"B-{repo}-{index}".encode()).hexdigest(),
        },
        "candidate_record_sha256": hashlib.sha256(
            f"candidate-{repo}-{index}".encode()
        ).hexdigest(),
    }


def test_selection_is_deterministic_and_enforces_10_10_10() -> None:
    pools = {}
    for spec in REPOSITORIES:
        values = [_pool_candidate(spec.stratum, index) for index in range(14)]
        pools[spec.stratum] = sorted(values, key=lambda value: value["selection_score"])
    first = select_candidates(pools)
    second = select_candidates(pools)
    assert first == second
    assert len(first) == 30
    assert [sample["global_index"] for sample in first] == list(range(30))
    assert {sample["identity"]["repo"] for sample in first[:10]} == {"flask"}
    assert {sample["identity"]["repo"] for sample in first[10:20]} == {"requests"}
    assert {sample["identity"]["repo"] for sample in first[20:]} == {"httpx"}
    for repo in ("flask", "requests", "httpx"):
        paths = [
            sample["identity"]["path"]
            for sample in first
            if sample["identity"]["repo"] == repo
        ]
        assert max(paths.count(path) for path in set(paths)) <= 3
        assert max(paths.count(path) for path in set(paths)) == 3


def test_selection_skips_duplicate_commit_a_and_b_without_relaxing() -> None:
    pools = {}
    for spec in REPOSITORIES:
        values = [_pool_candidate(spec.stratum, index) for index in range(13)]
        for index, value in enumerate(values):
            value["selection_score"] = f"{index:064x}"
            value["identity"]["path"] = f"root/unique_{index}.py"
        if spec.stratum == "flask":
            values[1]["identity"]["child"] = values[0]["identity"]["child"]
            values[2]["token_hashes"]["A"] = values[0]["token_hashes"]["A"]
            values[3]["token_hashes"]["B"] = values[0]["token_hashes"]["B"]
        pools[spec.stratum] = values
    selected = select_candidates(pools)
    assert len(selected) == 30
    for repo in ("flask", "requests", "httpx"):
        subset = [row for row in selected if row["identity"]["repo"] == repo]
        assert len({row["identity"]["child"] for row in subset}) == 10
        assert len({row["token_hashes"]["A"] for row in subset}) == 10
        assert len({row["token_hashes"]["B"] for row in subset}) == 10


def test_selection_aborts_instead_of_relaxing_short_pool() -> None:
    pools = {
        spec.stratum: [_pool_candidate(spec.stratum, index) for index in range(9)]
        for spec in REPOSITORIES
    }
    with pytest.raises(RuntimeError, match="not ten"):
        select_candidates(pools)
