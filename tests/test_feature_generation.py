
"""Feature-generation tests (FASE 35.8 updated).

The hinge expectations below were revised in FASE 35.8: the old ENMeval-style
2-cut (mean +/- 1 SD, max(0, x-cut)) hinge was REPLACED by the official
maxnet hinge (50 knots, 98 features/variable, hingeval clamped to [0,1]).
See tests/test_hinge_maxnet.py for the isolated hinge validation and
audit_jsonl/phase35_7_lqh_comparison.json for the audit that mandated the
change (current_python_matches_maxnet: NO).
"""

import numpy as np
import pytest

from pyenmeval.feature_generation import (
    MAXNET_HINGE_FEATURES,
    generate_features,
    l_features,
    q_features,
    lq_features,
    lqh_features,
    lqh_from_config,
    maxnet_hinge,
)


def test_lqh_singles_feature_count_and_order():
    env = np.array([[0.0], [1.0], [2.0], [3.0], [4.0]])
    X, names = generate_features(env, "lqh", var_names=["x"])

    n_expected = 2 + MAXNET_HINGE_FEATURES          # L + Q + 98 hinge
    assert X.shape == (5, n_expected)               # (5, 100)
    H, hinge_names = maxnet_hinge(env[:, 0], var_name="x")
    # FASE 35.9: model.matrix term-label names ('x', 'I(x^2)'), not _linear/_quadratic
    assert names == ["x", "I(x^2)"] + hinge_names

    x = env[:, 0]
    np.testing.assert_allclose(X[:, 0], x, atol=1e-12)
    np.testing.assert_allclose(X[:, 1], x ** 2, atol=1e-12)
    # hinge block matches the official maxnet generator exactly
    np.testing.assert_array_equal(X[:, 2:], H)


def test_lqh_repeated_values():
    """Constant variable: R/maxnet yields NaN hinge cells (0/0); reproduced
    deliberately per FASE 35.8 PASO 4E — no invented zero fallback."""
    env = np.array([[2.0], [2.0], [2.0], [2.0], [2.0]])
    X, names = generate_features(env, "lqh", var_names=["x"])

    n_expected = 2 + MAXNET_HINGE_FEATURES
    assert X.shape == (5, n_expected)
    H, hinge_names = maxnet_hinge(env[:, 0], var_name="x")
    assert names == ["x", "I(x^2)"] + hinge_names

    x = env[:, 0]
    np.testing.assert_allclose(X[:, 0], 2.0, atol=1e-12)
    np.testing.assert_allclose(X[:, 1], 4.0, atol=1e-12)
    assert np.isnan(X[:, 2:]).all()                # reference NaN behaviour


def test_lqh_extreme_values():
    env = np.array([[-100.0], [0.0], [1.0], [2.0], [100.0]])
    X, names = generate_features(env, "lqh", var_names=["x"])

    n_expected = 2 + MAXNET_HINGE_FEATURES
    assert X.shape == (5, n_expected)
    H, hinge_names = maxnet_hinge(env[:, 0], var_name="x")
    assert names == ["x", "I(x^2)"] + hinge_names

    x = env[:, 0]
    np.testing.assert_allclose(X[:, 0], x, atol=1e-12)
    np.testing.assert_allclose(X[:, 1], x ** 2, atol=1e-12)
    np.testing.assert_array_equal(X[:, 2:], H)
    # hinge values are clamped ramps in [0, 1] even for a 200-unit span
    assert np.nanmin(X[:, 2:]) >= 0.0 and np.nanmax(X[:, 2:]) <= 1.0
    # min and max rows of the hinge block are all-0 / all-1 (both are knots)
    np.testing.assert_allclose(X[0, 2:], np.zeros(MAXNET_HINGE_FEATURES), atol=1e-12)
    np.testing.assert_allclose(X[4, 2:], np.ones(MAXNET_HINGE_FEATURES), atol=1e-12)

