from __future__ import annotations

import json

from experiments import e10_qwen_layer_sweep as e10
from experiments import e10_qwen_layer_sweep_analyze_v1_1_2 as amendment


def test_canonical_json_reordering_retains_exact_frozen_path_set() -> None:
    persisted = json.loads(json.dumps({path: {} for path in e10.PATH_IDS}, sort_keys=True))
    assert tuple(persisted) != e10.PATH_IDS
    e10._validate_persisted_path_set(persisted)  # pylint: disable=protected-access


def test_boolean_agreement_is_the_only_boolean_numeric_coercion() -> None:
    assert amendment.finite_float_with_boolean_agreement(True, name="agreement") == 1.0
    assert amendment.finite_float_with_boolean_agreement(False, name="agreement") == 0.0
    try:
        amendment.finite_float_with_boolean_agreement(True, name="kl")
    except RuntimeError:
        pass
    else:
        raise AssertionError("non-agreement Booleans must remain invalid")
