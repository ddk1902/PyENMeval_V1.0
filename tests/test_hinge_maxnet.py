"""FASE 35.8 — isolated unit tests for the OFFICIAL maxnet hinge generator.

Reference: ``mrmaxent/maxnet`` R sources ``R/hinge.R`` + ``R/hingeval.R``:

    k <- seq(min, max, length = nknots)                      # 50 knots
    lh <- hingeval(w, k[j], max)   for j in 0..48            # 49 columns
    rh <- hingeval(w, min, k[j])   for j in 1..49            # 49 columns
    hingeval(x, min, max) = min(1, max(0, (x - min) / (max - min)))

Expected matrices in these tests are built by ``_expected_hinge`` INDEPENDENTLY
from that specification (plain Python floats, explicit loops) and are never
obtained by calling the implementation under test.

Covered PASO 5 requirements: column count (98), knot count (50), column
order, names, numeric values, extreme values, repeated values, constant
variable (NaN, PASO 4E) and prediction (training knots reused).
"""

import re

import numpy as np
import pytest

from pyenmeval.feature_generation import (
    MAXNET_HINGE_FEATURES,
    MAXNET_NKNOTS,
    generate_features,
    hingeval,
    maxnet_hinge,
    maxnet_hinge_knots,
    maxnet_hinge_names,
    maxnet_hinge_transform,
)


# ---------------------------------------------------------------------------
# independent reference builder
# ---------------------------------------------------------------------------

def _expected_hinge(x, nknots=50):
    """Build the maxnet hinge matrix independently from the FASE 35.7 reference.

    Uses plain Python floats and explicit loops so it does not share any code
    path (not even ``np.linspace``) with the implementation under test.
    """
    vals = [float(v) for v in np.asarray(x, dtype=float).ravel()]
    lo, hi = min(vals), max(vals)
    if hi == lo:
        # R: (x - lo) / (hi - lo) is 0/0 -> NaN for every cell (PASO 4E).
        return np.full((len(vals), 2 * nknots - 2), np.nan)
    knots = [lo + (hi - lo) * i / (nknots - 1) for i in range(nknots)]
    cols = []
    for j in range(nknots - 1):            # lh: h(k[j], max)
        a = knots[j]
        cols.append([min(1.0, max(0.0, (v - a) / (hi - a))) for v in vals])
    for j in range(1, nknots):             # rh: h(min, k[j])
        b = knots[j]
        cols.append([min(1.0, max(0.0, (v - lo) / (b - lo))) for v in vals])
    return np.array(cols, dtype=float).T


# ---------------------------------------------------------------------------
# PASO 5.1 / 5.2 — counts: 98 features, 50 knots
# ---------------------------------------------------------------------------

def test_hinge_feature_count_is_98():
    x = [0.0, 1.0, 2.0, 3.0, 4.0]
    H, names = maxnet_hinge(x, var_name="x")

    assert H.shape == (5, 98)
    assert len(names) == 98
    assert MAXNET_NKNOTS == 50
    assert MAXNET_HINGE_FEATURES == 98 == 2 * 50 - 2


def test_hinge_knot_count_is_50_and_evenly_spaced():
    x = [0.0, 1.0, 2.0, 3.0, 4.0]
    knots = maxnet_hinge_knots(x)

    assert knots.shape == (50,)
    assert knots[0] == pytest.approx(0.0)   # == min(x)
    assert knots[-1] == pytest.approx(4.0)  # == max(x)
    # evenly spaced: constant step, matching seq(min, max, length.out = 50)
    steps = np.diff(knots)
    np.testing.assert_allclose(steps, steps[0], atol=1e-15)
    assert steps[0] == pytest.approx((4.0 - 0.0) / 49)


def test_hinge_generalised_nknots_rule():
    # maxnet's documented rule: 2*nknots - 2 features (R example uses nknots=10)
    x = [0.0, 5.0, 10.0]
    H, names = maxnet_hinge(x, nknots=10, var_name="v")
    assert H.shape == (3, 18)
    assert len(names) == 18 == 2 * 10 - 2
    assert maxnet_hinge_knots(x, nknots=10).shape == (10,)


# ---------------------------------------------------------------------------
# PASO 5.3 — column order: 49 lh columns first, then 49 rh columns
# ---------------------------------------------------------------------------

def test_hinge_column_order_lh_then_rh():
    x = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    H, _ = maxnet_hinge(x, var_name="x")
    knots = maxnet_hinge_knots(x)
    lo, hi = float(x.min()), float(x.max())

    # lh block: h(k[j], max) — knot in the FIRST slot, max fixed in the second
    for j in range(49):
        expected = np.minimum(1.0, np.maximum(0.0, (x - knots[j]) / (hi - knots[j])))
        np.testing.assert_allclose(H[:, j], expected, atol=1e-12,
                                   err_msg=f"lh column {j} out of order/values")

    # rh block: h(min, knot) — min fixed in the FIRST slot, knot in the second
    for j in range(1, 50):
        expected = np.minimum(1.0, np.maximum(0.0, (x - lo) / (knots[j] - lo)))
        np.testing.assert_allclose(H[:, 48 + j], expected, atol=1e-12,
                                   err_msg=f"rh column {48 + j} out of order/values")

    # structural signature from the R source: lh[0] and rh[48] are both h(min, max)
    np.testing.assert_allclose(H[:, 0], (x - lo) / (hi - lo), atol=1e-12)
    np.testing.assert_array_equal(H[:, 0], H[:, 97])
    # first rh column has the shortest ramp: x=1 is already past knot[1]=4/49
    assert H[1, 49] == pytest.approx(1.0)


# ---------------------------------------------------------------------------
# PASO 5.4 — names: hinge(<var>):<a>:<b>, R-formatted, predict-compatible
# ---------------------------------------------------------------------------

def test_hinge_names_match_reference_format():
    x = [0.0, 1.0, 2.0, 3.0, 4.0]
    _, names = maxnet_hinge(x, var_name="x")

    # first lh name: h(min, max) with R-formatted values
    assert names[0] == "hinge(x):0:4"
    # second lh name: first interior knot = 4/49 = 0.08163265306122448…
    # R as.character() prints 15 significant digits: 0.0816326530612245
    assert names[1] == "hinge(x):0.0816326530612245:4"
    # boundary between the lh and rh blocks
    assert names[48] == "hinge(x):3.91836734693878:4"    # last lh: h(k[48], max)
    assert names[49] == "hinge(x):0:0.0816326530612245"  # first rh: h(min, k[1])
    assert names[-1] == "hinge(x):0:4"                   # last rh = h(min, max)
    for n in names:
        assert n.startswith("hinge(x):")
        assert len(n.split(":")) == 3


def test_hinge_names_parse_like_predict_maxnet():
    """``predict.maxnet`` maps beta names via
    ``sub("hinge\\((.*)\\):(.*):(.*)$", "hingeval(\\1,\\2,\\3)", ...)``.

    Every name must parse to (var, a, b) and the parsed (a, b) must rebuild
    the very same column — i.e. the name encodes the transform used at
    prediction time (R round-trip compatibility).
    """
    x = [0.0, 1.0, 2.0, 3.0, 4.0]
    H, names = maxnet_hinge(x, var_name="bioclim")
    pattern = re.compile(r"hinge\((.*)\):(.*):(.*)$")

    for i, n in enumerate(names):
        m = pattern.match(n)
        assert m is not None, f"name not parseable by predict.maxnet regex: {n}"
        var, a_str, b_str = m.group(1), m.group(2), m.group(3)
        assert var == "bioclim"
        a, b = float(a_str), float(b_str)
        expected = np.minimum(1.0, np.maximum(0.0, (np.asarray(x, float) - a) / (b - a)))
        np.testing.assert_allclose(H[:, i], expected, atol=1e-12,
                                   err_msg=f"column {i} ({n}) inconsistent with parsed a,b")


# ---------------------------------------------------------------------------
# PASO 5.5 / PASO 6 — numeric values vs independently built reference
# ---------------------------------------------------------------------------

def test_hinge_numeric_values_A_normal():
    x = [0.0, 1.0, 2.0, 3.0, 4.0]                     # PASO 4.A
    H, _ = maxnet_hinge(x, var_name="x")
    expected = _expected_hinge(x)

    assert H.shape == expected.shape == (5, 98)
    delta = np.abs(expected - H)
    assert float(np.nanmax(delta)) < 1e-12
    assert np.allclose(expected, H, atol=1e-12, rtol=0)


def test_hinge_numeric_values_B_negative():
    x = [-5.0, -2.0, 0.0, 3.0, 7.0]                   # PASO 4.B
    H, _ = maxnet_hinge(x, var_name="x")
    expected = _expected_hinge(x)

    assert H.shape == (5, 98)
    assert np.allclose(expected, H, atol=1e-12, rtol=0)
    # clamped ramp: strictly within the closed unit interval
    assert np.nanmin(H) >= 0.0 and np.nanmax(H) <= 1.0


def test_hinge_numeric_values_C_extremes():
    x = [-100.0, -50.0, 0.0, 50.0, 100.0]              # PASO 4.C
    H, _ = maxnet_hinge(x, var_name="x")
    expected = _expected_hinge(x)

    assert H.shape == (5, 98)
    assert np.allclose(expected, H, atol=1e-12, rtol=0)
    assert np.nanmin(H) >= 0.0 and np.nanmax(H) <= 1.0
    # both endpoints are knots: h(a,b)=0 at a, h(a,b)=1 at b for EVERY column
    np.testing.assert_allclose(H[0, :], np.zeros(98), atol=1e-12)
    np.testing.assert_allclose(H[4, :], np.ones(98), atol=1e-12)
    # mid row holds a genuine mix of 0 / intermediate / 1 values
    row = H[2, :]
    assert row.min() == 0.0 and row.max() == 1.0
    assert np.any((row > 0.0) & (row < 1.0))


def test_hinge_numeric_values_D_repeated():
    x = [0.0, 0.0, 1.0, 1.0, 2.0, 2.0]                # PASO 4.D
    H, names = maxnet_hinge(x, var_name="x")
    expected = _expected_hinge(x)

    assert H.shape == (6, 98)
    assert len(names) == 98
    assert np.allclose(expected, H, atol=1e-12, rtol=0)
    # rows with equal inputs are bitwise identical
    np.testing.assert_array_equal(H[0], H[1])
    np.testing.assert_array_equal(H[2], H[3])
    np.testing.assert_array_equal(H[4], H[5])
    np.testing.assert_allclose(H[0, :], np.zeros(98), atol=1e-12)
    np.testing.assert_allclose(H[4, :], np.ones(98), atol=1e-12)


# ---------------------------------------------------------------------------
# PASO 4.E — constant variable: reproduce R's NaN, do NOT invent a fallback
# ---------------------------------------------------------------------------

def test_hinge_numeric_values_E_constant_nan_like_r():
    x = [5.0, 5.0, 5.0, 5.0, 5.0]                      # PASO 4.E
    H, names = maxnet_hinge(x, var_name="x")

    # knots collapse: seq(5, 5, length.out=50) is 50 copies of 5
    knots = maxnet_hinge_knots(x)
    assert knots.shape == (50,)
    assert np.all(knots == 5.0)
    # every cell is 0/0 = NaN in R; reproduced deliberately (no safe fallback)
    assert H.shape == (5, 98)
    assert np.isnan(H).all()
    # names come from knots (which still exist), so they remain well-formed
    assert len(names) == 98
    assert names[0] == "hinge(x):5:5"
    assert names[-1] == "hinge(x):5:5"


def test_hingeval_formula_matches_r_source():
    # hingeval(x, min, max) = pmin(1, pmax(0, (x-min)/(max-min)))
    x = np.array([-1.0, 0.0, 0.5, 1.0, 2.0])
    got = hingeval(x, 0.0, 1.0)
    np.testing.assert_allclose(got, [0.0, 0.0, 0.5, 1.0, 1.0], atol=1e-15)
    # a == b -> 0/0 = NaN (R reference behaviour)
    assert np.isnan(hingeval(np.array([5.0]), 5.0, 5.0)).all()


# ---------------------------------------------------------------------------
# PASO 5.8 — prediction: same transformation, knots frozen from training
# ---------------------------------------------------------------------------

def test_hinge_prediction_reuses_training_knots():
    """``predict.maxnet`` never recomputes knots from prediction data: it
    evaluates hingeval(new_x, a, b) with the (a, b) captured at training.
    ``maxnet_hinge_transform`` must therefore apply TRAINING knots to new x.
    """
    x_train = [0.0, 1.0, 2.0, 3.0, 4.0]
    knots = maxnet_hinge_knots(x_train)

    # new data well OUTSIDE the training range
    x_new = [-50.0, 0.5, 4.5, 1000.0]
    H_new, names_new = maxnet_hinge_transform(x_new, knots, var_name="x")

    assert H_new.shape == (4, 98)
    # names must be IDENTICAL to training names (betas are fixed at training)
    _, names_train = maxnet_hinge(x_train, var_name="x")
    assert names_new == names_train
    # expected values recomputed from the FROZEN training knots (never from
    # x_new's own range, which is far wider here)
    lo, hi = float(knots[0]), float(knots[-1])
    cols = []
    for j in range(49):                       # lh: h(k[j], max)
        a = float(knots[j])
        cols.append([min(1.0, max(0.0, (v - a) / (hi - a))) for v in x_new])
    for j in range(1, 50):                    # rh: h(min, k[j])
        b = float(knots[j])
        cols.append([min(1.0, max(0.0, (v - lo) / (b - lo))) for v in x_new])
    expected = np.array(cols, dtype=float).T
    assert expected.shape == (4, 98)
    assert np.allclose(expected, H_new, atol=1e-12, rtol=0)
    # clamping: out-of-range prediction saturates instead of extrapolating
    assert np.all(H_new[0] == 0.0)    # below min -> every ramp at 0
    assert np.all(H_new[3] == 1.0)    # above max -> every ramp at 1
    assert np.nanmin(H_new) >= 0.0 and np.nanmax(H_new) <= 1.0


def test_hinge_prediction_equals_training_transform():
    """Transforming the training data with its own knots must reproduce
    ``maxnet_hinge`` exactly (fit/predict consistency, bitwise)."""
    x_train = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    knots = maxnet_hinge_knots(x_train)

    H_fit, names_fit = maxnet_hinge(x_train, var_name="x")
    H_pred, names_pred = maxnet_hinge_transform(x_train, knots, var_name="x")

    np.testing.assert_array_equal(H_fit, H_pred)
    assert names_fit == names_pred


def test_generate_features_lqh_uses_maxnet_hinge_block():
    """FASE 35.8: generate_features('lqh') must carry the 98-column maxnet
    hinge block per variable (integration point of this module only)."""
    env = np.array([[0.0, 10.0],
                    [1.0, 20.0],
                    [2.0, 30.0],
                    [3.0, 40.0],
                    [4.0, 50.0]])
    X, names = generate_features(env, "lqh", var_names=["a", "b"])

    # 2 vars x (1 L + 1 Q + 98 H) = 200 columns
    assert X.shape == (5, 200)
    H_a, names_a = maxnet_hinge(env[:, 0], var_name="a")
    H_b, names_b = maxnet_hinge(env[:, 1], var_name="b")

    # FASE 35.9: class-grouped layout [a, b, I(a^2), I(b^2), hinge(a)*98, hinge(b)*98]
    assert names == (
        ["a", "b", "I(a^2)", "I(b^2)"] + names_a + names_b
    )
    np.testing.assert_array_equal(X[:, 0], env[:, 0])          # a linear
    np.testing.assert_array_equal(X[:, 1], env[:, 1])          # b linear
    np.testing.assert_array_equal(X[:, 2], env[:, 0] ** 2)     # I(a^2)
    np.testing.assert_array_equal(X[:, 3], env[:, 1] ** 2)     # I(b^2)
    np.testing.assert_array_equal(X[:, 4:102], H_a)            # a hinge block
    np.testing.assert_array_equal(X[:, 102:200], H_b)          # b hinge block



