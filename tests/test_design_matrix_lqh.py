"""FASE 35.9 — design-matrix integration tests (L / Q / LQ / LQH).

Contract derived from the R sources fetched in FASE 35.8 (no R runtime):

    maxnet.formula.R:
        if (grepl("l", classes)) terms <- c(terms, paste(cont, collapse=" + "))
        if (grepl("q", classes)) terms <- c(terms, paste("I(", cont, "^2)", ...))
        if (grepl("h", classes)) terms <- c(terms, paste("hinge(", cont, ")", ...))
        formula(paste("~", paste(terms, collapse=" + "), "-1"))

=> class-grouped column order (all L, then all Q, then all H; variables in
data order inside each group), model.matrix term-label names
``a`` / ``I(a^2)`` / ``hinge(a):<lo>:<hi>``, no intercept.  For p=2 the
'lqh' matrix has 200 columns (= 100p; NOT the FASE 35.7 figure 202).

Expected matrices are built INDEPENDENTLY by ``_ref_matrix`` with plain
Python floats and explicit loops -- never by calling the implementation
under test.
"""

import numpy as np
import pytest

from pyenmeval.feature_generation import (
    MAXNET_HINGE_FEATURES,
    fit_feature_schema,
    generate_features,
    generate_features_transform,
)

# deterministic datasets (PASO 4 + PASO 12), no random data
TRAIN = np.array([[0.0, 10.0],
                  [1.0, 20.0],
                  [2.0, 30.0],
                  [3.0, 40.0],
                  [4.0, 50.0]])
NEW = np.array([[-10.0, 0.0],        # outside training range on both vars
                [0.5, 15.0],
                [2.0, 30.0],
                [4.5, 45.0],
                [100.0, 200.0]])
VARS = ["a", "b"]


def _r_fmt(v):
    """R as.character() for doubles: up to 15 significant digits."""
    return f"{float(v) + 0.0:.15g}"


def _ref_hinge(vals, var, knots=None):
    """Independent maxnet::hinge (R/hinge.R) via explicit loops."""
    v = [float(t) for t in vals]
    n = len(v)
    if knots is None:
        lo, hi = min(v), max(v)
        if hi == lo:
            # R: (x - min) / (max - min) = 0/0 -> NaN in every cell,
            # every name is ':min:max' (reproduced, no fallback).
            return np.full((n, 98), np.nan), [
                f"hinge({var}):{_r_fmt(lo)}:{_r_fmt(hi)}"] * 98
        # FASE 35.9 mandate: knots == np.linspace(min(x), max(x), 50)
        # (the manual lo + (hi-lo)*i/49 form differs in 1 ULP at some knots
        #  and thus at the 15-significant-digit names; np.linspace is the
        #  reference convention, matching production maxnet_hinge_knots).
        knots = np.linspace(lo, hi, 50)
    lo, hi = float(knots[0]), float(knots[-1])
    cols, names = [], []
    for j in range(49):                       # lh: hingeval(x, k[j], max)
        a = float(knots[j])
        d = hi - a
        cols.append([float("nan") if d == 0 else min(1.0, max(0.0, (t - a) / d))
                     for t in v])
        names.append(f"hinge({var}):{_r_fmt(a)}:{_r_fmt(hi)}")
    for j in range(1, 50):                    # rh: hingeval(x, min, k[j])
        b = float(knots[j])
        d = b - lo
        cols.append([float("nan") if d == 0 else min(1.0, max(0.0, (t - lo) / d))
                     for t in v])
        names.append(f"hinge({var}):{_r_fmt(lo)}:{_r_fmt(b)}")
    return np.array(cols, dtype=float).T, names


def _ref_matrix(env, code, var_names, knots=None, clamp=None, feature_clamp=None):
    """Independent model.matrix equivalent: [L group][Q group][H group].

    knots        : {var: frozen training knots} -> prediction path
    clamp        : (var_mins, var_maxs)         -> predict.maxnet clamp=TRUE
    feature_clamp: (feature_mins, feature_maxs) -> predict.maxnet feature clamp
    """
    x = np.asarray(env, dtype=float)
    n, p = x.shape
    if clamp is not None:
        x = x.copy()
        for j in range(p):
            x[:, j] = np.clip(x[:, j], clamp[0][j], clamp[1][j])

    cols, names = [], []
    if "l" in code:
        for j in range(p):
            cols.append(x[:, j])
            names.append(var_names[j])
    if "q" in code:
        for j in range(p):
            cols.append(x[:, j] ** 2)
            names.append(f"I({var_names[j]}^2)")
    if "h" in code:
        for j in range(p):
            k = None if knots is None else knots[var_names[j]]
            H, nm = _ref_hinge(x[:, j].tolist(), var_names[j], knots=k)
            for c in range(H.shape[1]):
                cols.append(H[:, c])
            names.extend(nm)

    M = np.column_stack(cols) if cols else np.zeros((n, 0))
    if feature_clamp is not None:
        for k in range(M.shape[1]):
            lo, hi = feature_clamp[0][k], feature_clamp[1][k]
            if np.isnan(lo) or np.isnan(hi):
                M[:, k] = np.nan       # R pmin/pmax with NA bound -> NA
            else:
                M[:, k] = np.clip(M[:, k], lo, hi)
    return M, names


# ---------------------------------------------------------------------------
# PASO 6 / 7 / 8 / 9 — full-matrix comparisons (values, names AND order)
# ---------------------------------------------------------------------------

def test_l_features_match_reference():
    """L = x; p=2 -> 2 features, names 'a','b' (model.matrix term labels)."""
    X, names = generate_features(TRAIN, "l", var_names=VARS)
    E, e_names = _ref_matrix(TRAIN, "l", VARS)

    assert X.shape == E.shape == (5, 2)           # no intercept (-1 in R)
    assert names == e_names == ["a", "b"]
    delta = np.abs(X - E)
    assert float(np.nanmax(delta)) < 1e-12
    np.testing.assert_allclose(X[:, 0], TRAIN[:, 0], atol=1e-12, rtol=0)
    np.testing.assert_allclose(X[:, 1], TRAIN[:, 1], atol=1e-12, rtol=0)


def test_q_features_match_reference():
    """Q = x^2; p=2 -> 2 features, names 'I(a^2)','I(b^2)'."""
    X, names = generate_features(TRAIN, "q", var_names=VARS)
    E, e_names = _ref_matrix(TRAIN, "q", VARS)

    assert X.shape == E.shape == (5, 2)
    assert names == e_names == ["I(a^2)", "I(b^2)"]
    delta = np.abs(X - E)
    assert float(np.nanmax(delta)) < 1e-12
    np.testing.assert_allclose(X[:, 0], TRAIN[:, 0] ** 2, atol=1e-12, rtol=0)
    np.testing.assert_allclose(X[:, 1], TRAIN[:, 1] ** 2, atol=1e-12, rtol=0)


def test_lq_features_match_reference():
    """LQ = L + Q in maxnet order: ALL linear first, then ALL quadratic."""
    X, names = generate_features(TRAIN, "lq", var_names=VARS)
    E, e_names = _ref_matrix(TRAIN, "lq", VARS)

    assert X.shape == E.shape == (5, 4)           # 2L + 2Q
    assert names == e_names == ["a", "b", "I(a^2)", "I(b^2)"]
    delta = np.abs(X - E)
    assert float(np.nanmax(delta)) < 1e-12

    # the class groups must literally be the 'l' and 'q' outputs, concatenated
    X_l, _ = generate_features(TRAIN, "l", var_names=VARS)
    X_q, _ = generate_features(TRAIN, "q", var_names=VARS)
    np.testing.assert_array_equal(X[:, :2], X_l)
    np.testing.assert_array_equal(X[:, 2:], X_q)


def test_lqh_features_match_reference():
    """LQH full matrix vs independent reference: 200 = 100p columns (NOT 202)."""
    X, names = generate_features(TRAIN, "lqh", var_names=VARS)
    E, e_names = _ref_matrix(TRAIN, "lqh", VARS)

    per_var = 2 + MAXNET_HINGE_FEATURES                       # 100
    assert X.shape == E.shape == (5, 2 * per_var)             # (5, 200)
    assert 2 * per_var == 100 * len(VARS)                     # 100p rule
    assert names == e_names
    delta = np.abs(X - E)
    assert float(np.nanmax(delta)) < 1e-12
    assert np.allclose(X, E, atol=1e-12, rtol=0)


def test_lqh_column_order():
    """Order must come from maxnet.formula, NOT from the old per-variable
    Python layout: [a, b] [I(a^2), I(b^2)] [hinge(a):*98] [hinge(b):*98]."""
    X, names = generate_features(TRAIN, "lqh", var_names=VARS)

    # L group (all variables), then Q group, then H group
    assert names[:2] == ["a", "b"]
    assert names[2:4] == ["I(a^2)", "I(b^2)"]
    # hinge groups in data order, 98 columns each
    assert all(n.startswith("hinge(a):") for n in names[4:102])
    assert all(n.startswith("hinge(b):") for n in names[102:200])
    assert len(names) == 200

    # values sit exactly in those positions (catches any silent reorder)
    np.testing.assert_array_equal(X[:, 0], TRAIN[:, 0])
    np.testing.assert_array_equal(X[:, 1], TRAIN[:, 1])
    np.testing.assert_array_equal(X[:, 2], TRAIN[:, 0] ** 2)
    np.testing.assert_array_equal(X[:, 3], TRAIN[:, 1] ** 2)
    H_a, _ = _ref_hinge(TRAIN[:, 0].tolist(), "a")
    H_b, _ = _ref_hinge(TRAIN[:, 1].tolist(), "b")
    np.testing.assert_array_equal(X[:, 4:102], H_a)
    np.testing.assert_array_equal(X[:, 102:200], H_b)

    # inside each hinge block: 49 lh columns then 49 rh (hinge.R order)
    lo_a, hi_a = 0.0, 4.0
    lh0 = min(1.0, max(0.0, (TRAIN[0, 0] - lo_a) / (hi_a - lo_a)))
    assert X[0, 4] == pytest.approx(lh0)                # lh[0] = h(min, max)
    assert X[0, 101] == pytest.approx(lh0)              # rh[48] = h(min, max)


def test_lqh_duplicate_columns():
    """hinge.R inherently yields lh[0] = rh[48] = h(min, max) with the SAME
    colname. R does not de-duplicate -> we must NOT either (PASO 9)."""
    X, names = generate_features(TRAIN, "lqh", var_names=VARS)

    # duplicate pair inside each variable's hinge block:
    # var 'a': lh[0] at col 4, rh[48] at col 4+97 = 101
    # var 'b': lh[0] at col 102, rh[48] at col 102+97 = 199
    assert names[4] == names[101] == "hinge(a):0:4"
    assert names[102] == names[199] == "hinge(b):10:50"
    np.testing.assert_array_equal(X[:, 4], X[:, 101])   # bitwise equal values
    np.testing.assert_array_equal(X[:, 102], X[:, 199])

    # exactly two duplicated name pairs, and duplicates PRESERVED in place
    from collections import Counter
    counts = Counter(names)
    dups = {k: c for k, c in counts.items() if c > 1}
    assert dups == {"hinge(a):0:4": 2, "hinge(b):10:50": 2}
    assert len(names) == 200            # no dedup, no renaming for uniqueness


# ---------------------------------------------------------------------------
# PASO 11 — prediction: knots FROZEN at training, same schema for new data
# ---------------------------------------------------------------------------

def test_lqh_prediction_uses_training_knots():
    """train -> freeze knots -> transform new data -> SAME feature schema.

    New data lies OUTSIDE the training range on purpose: if knots (or the
    variable clamp) were recomputed from the prediction data, values AND
    names would differ from the frozen-training reference.
    """
    schema = fit_feature_schema(TRAIN, "lqh", var_names=VARS)
    X_new, names_new = generate_features_transform(NEW, schema)
    X_train, names_train = generate_features(TRAIN, "lqh", var_names=VARS)

    # 1) names AND order identical to training (betas fixed at training)
    assert names_new == names_train
    assert X_new.shape == (5, 200) == X_train.shape

    # 2) values == independent reference built from the FROZEN training
    #    knots + predict.maxnet clamp=TRUE (var ranges and feature ranges)
    E, e_names = _ref_matrix(
        NEW, "lqh", VARS,
        knots=schema["knots"],
        clamp=(schema["var_mins"], schema["var_maxs"]),
        feature_clamp=(schema["feature_mins"], schema["feature_maxs"]),
    )
    assert e_names == names_new
    delta = np.abs(X_new - E)
    assert float(np.nanmax(delta)) < 1e-12
    assert np.allclose(X_new, E, atol=1e-12, rtol=0)

    # 3) knots are NOT recomputed from prediction data: a naive rebuild on
    #    NEW would use knots over [-10, 100] x [0, 200] -> different schema
    X_naive, names_naive = generate_features(NEW, "lqh", var_names=VARS)
    assert names_naive != names_train          # names embed the frozen knots
    assert not np.allclose(X_new[:, 4:], X_naive[:, 4:], atol=1e-12)

    # 4) out-of-range predictors saturate (clamped), never extrapolate
    assert float(np.nanmin(X_new)) >= 0.0      # a in [0,4] -> clamped rows
    assert X_new[0, 0] == pytest.approx(0.0)   # a=-10  -> clamped to varmin
    assert X_new[0, 1] == pytest.approx(10.0)  # b=0    -> clamped to varmin
    assert X_new[4, 0] == pytest.approx(4.0)   # a=100  -> clamped to varmax
    assert X_new[4, 1] == pytest.approx(50.0)  # b=200  -> clamped to varmax


def test_prediction_training_data_reproduces_training_matrix():
    """Transforming the TRAINING data with its own schema must reproduce
    the training matrix exactly (fit/predict consistency)."""
    schema = fit_feature_schema(TRAIN, "lqh", var_names=VARS)
    X_train, names_train = generate_features(TRAIN, "lqh", var_names=VARS)
    X_redo, names_redo = generate_features_transform(TRAIN, schema)

    assert names_redo == names_train
    np.testing.assert_array_equal(X_redo, X_train)   # bitwise


# ---------------------------------------------------------------------------
# PASO 12 — special cases (A is TRAIN/NEW above)
# ---------------------------------------------------------------------------

def test_special_case_B_negative_values():
    """B: negative values on both variables — full LQH matrix vs reference."""
    env = np.array([[-5.0, -10.0],
                    [-2.0, -3.0],
                    [0.0, 1.0],
                    [3.0, 4.0],
                    [7.0, 9.0]])
    X, names = generate_features(env, "lqh", var_names=VARS)
    E, e_names = _ref_matrix(env, "lqh", VARS)

    assert X.shape == (5, 200)
    assert names == e_names
    assert float(np.nanmax(np.abs(X - E))) < 1e-12
    # hinge ramps stay clamped in [0,1] for negative data too
    assert np.nanmin(X[:, 4:]) >= 0.0 and np.nanmax(X[:, 4:]) <= 1.0


def test_special_case_C_repeated_values():
    """C: repeated values (ties in min/max) — full matrix vs reference."""
    env = np.array([[1.0, 100.0],
                    [1.0, 100.0],
                    [2.0, 200.0],
                    [2.0, 200.0],
                    [3.0, 300.0]])
    X, names = generate_features(env, "lqh", var_names=VARS)
    E, e_names = _ref_matrix(env, "lqh", VARS)

    assert X.shape == (5, 200)
    assert names == e_names
    assert float(np.nanmax(np.abs(X - E))) < 1e-12
    assert np.isfinite(X[:, 4:]).all()      # ties are NOT the NaN case


def test_special_case_D_constant_variable():
    """D: constant variable — FASE 35.8 behaviour preserved: L/Q valid,
    hinge block all NaN (R 0/0), NO invented fallback, duplicates kept."""
    env = np.array([[5.0, 10.0],
                    [5.0, 20.0],
                    [5.0, 30.0],
                    [5.0, 40.0],
                    [5.0, 50.0]])
    X, names = generate_features(env, "lqh", var_names=VARS)
    E, e_names = _ref_matrix(env, "lqh", VARS)

    assert X.shape == (5, 200)
    assert names == e_names
    # reference equality with NaNs (both sides NaN in the 'a' hinge block)
    assert np.allclose(X, E, atol=1e-12, rtol=0, equal_nan=True)
    np.testing.assert_array_equal(X[:, 0], np.full(5, 5.0))   # L fine
    np.testing.assert_array_equal(X[:, 2], np.full(5, 25.0))  # Q fine
    assert np.isnan(X[:, 4:102]).all()                        # a hinges NaN
    assert np.isfinite(X[:, 102:200]).all()                   # b unaffected
    # duplicated name pair still present in the constant block
    assert names[4] == names[101] == "hinge(a):5:5"

    # prediction through a frozen schema keeps the NaN contract too
    schema = fit_feature_schema(env, "lqh", var_names=VARS)
    X_p, names_p = generate_features_transform(env, schema)
    assert names_p == names
    assert np.isnan(X_p[:, 4:102]).all()
    np.testing.assert_array_equal(X_p[:, 0], np.full(5, 5.0))
