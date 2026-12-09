from __future__ import annotations

import importlib.util
from pathlib import Path


MODULE_PATH = (
    Path(__file__).parents[1]
    / "theory"
    / "rope_prefix_counterexample.py"
)


def load_module():
    spec = importlib.util.spec_from_file_location("rope_prefix_counterexample", MODULE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_position_only_mapping_fails_after_prefix_mixing() -> None:
    result = load_module().run_counterexample()
    first, second = result["per_layer_errors"]

    assert first["mapped_key_relative_l2"] < 1e-12
    assert first["unmodified_value_relative_l2"] < 1e-12
    assert second["mapped_key_relative_l2"] > 1e-2
    assert second["unmodified_value_relative_l2"] > 1e-2
    assert result["teacher_forced_continuation_after_transplant"]["logits_max_abs"] > 1e-4
