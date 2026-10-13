
"""Matrix-level feature-generation tests (FASE 35.8 updated).

Hinge expectations revised in FASE 35.8: 'h' now means the official maxnet
hinge (98 features/variable) instead of the old 2-cut mean+/-1SD hinge, so
'lqh' width is 2 + 98 = 100 columns per variable (200 for two variables).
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


def test_lqh_two_variables():
    env = np.array([[0.0, 10.0],
                    [1.0, 20.0],
                    [2.0, 30.0],
                    [3.0, 40.0],
                    [4.0, 50.0]])
    X, names = generate_features(env, "lqh", var_names=["a", "b"])

    per_var = 2 + MAXNET_HINGE_FEATURES                # 100
    assert X.shape == (5, 2 * per_var)                 # (5, 200)

    H_a, names_a = maxnet_hinge(env[:, 0], var_name="a")
    H_b, names_b = maxnet_hinge(env[:, 1], var_name="b")
    # FASE 35.9: maxnet.formula groups terms BY CLASS:
    #   ~ a + b + I(a^2) + I(b^2) + hinge(a) + hinge(b) - 1
    assert names == ["a", "b", "I(a^2)", "I(b^2)"] + names_a + names_b

    # numeric checks: L block (a, b), Q block (a^2, b^2), then hinge blocks
    np.testing.assert_allclose(X[:, 0], env[:, 0], atol=1e-12)         # a linear
    np.testing.assert_allclose(X[:, 1], env[:, 1], atol=1e-12)         # b linear
    np.testing.assert_allclose(X[:, 2], env[:, 0] ** 2, atol=1e-12)    # I(a^2)
    np.testing.assert_allclose(X[:, 3], env[:, 1] ** 2, atol=1e-12)    # I(b^2)
    np.testing.assert_array_equal(X[:, 4:4 + MAXNET_HINGE_FEATURES], H_a)
    np.testing.assert_array_equal(
        X[:, 4 + MAXNET_HINGE_FEATURES:2 * per_var], H_b)


def test_lqh_combined_with_l_and_q():
    env = np.array([[0.0, 10.0],
                    [1.0, 20.0],
                    [2.0, 30.0],
                    [3.0, 40.0],
                    [4.0, 50.0]])

    X_lq, names_lq = generate_features(env, "lq", var_names=["a", "b"])
    X_lqh, names_lqh = generate_features(env, "lqh", var_names=["a", "b"])

    assert names_lq == ["a", "b", "I(a^2)", "I(b^2)"]
    H_a, names_a = maxnet_hinge(env[:, 0], var_name="a")
    H_b, names_b = maxnet_hinge(env[:, 1], var_name="b")
    assert names_lqh == (["a", "b", "I(a^2)", "I(b^2)"] + names_a + names_b)

    per_var = 2 + MAXNET_HINGE_FEATURES
    assert X_lq.shape == (5, 4)
    assert X_lqh.shape == (5, 2 * per_var)

    # lq shares the same class-grouped L/Q prefix as lqh (maxnet.formula order).
    np.testing.assert_array_equal(X_lq, X_lqh[:, :4])
    # and the hinge blocks are exactly the maxnet generator output
    np.testing.assert_array_equal(X_lqh[:, 4:4 + MAXNET_HINGE_FEATURES], H_a)
    np.testing.assert_array_equal(
        X_lqh[:, 4 + MAXNET_HINGE_FEATURES:2 * per_var], H_b)


def test_lqh_prediction_uses_same_features():
    rng = np.random.default_rng(1234)
    env_p = rng.normal(size=(5, 2))
    env_b = rng.normal(size=(50, 2))

    X_p, _ = generate_features(env_p, "lqh", var_names=["a", "b"])
    X_b, _ = generate_features(env_b, "lqh", var_names=["a", "b"])
    assert X_p.shape[1] == X_b.shape[1] == 2 * (2 + MAXNET_HINGE_FEATURES)

    X_all = np.vstack([X_p, X_b])
    y_all = np.concatenate([np.ones(len(X_p)), np.zeros(len(X_b))])

    from sklearn.linear_model import LogisticRegression
    model = LogisticRegression(solver="liblinear", max_iter=2000)
    model.fit(X_all, y_all)

    preds = model.predict_proba(X_all)[:, 1]
    assert np.isfinite(preds).all()
    assert len(np.unique(preds)) > 1
