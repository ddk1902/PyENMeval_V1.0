# tests/test_phase36_5_b_lambda_policy.py
# FASE 36.5-B: rejilla lambda original de maxnet 0.1.4 + seleccion del ultimo modelo.
#
# Evidencia (auditoria .audit_jsonl/phase36_5_b2_maxnet_source_audit.json):
#   Fuente original maxnet 0.1.4 (paquete R instalado) recuperada.
#   lambda = 10^(seq(4,0,length.out=200)) * sum(reg)/length(reg) * sum(p)/sum(weights)
#   weights = p + (1-p)*100 ; standardize=FALSE ; alpha=1 ; penalty.factor=reg
#   maxnet reporta la columna 200 (ultimo / lambda minimo).
#
# CONFIRMED: la rejilla reproduce H_lambda.csv bit-exact (max|diff| = 0.0) y la
#   seleccion es el ultimo punto del camino.
# NOT_CONFIRMED: equivalencia numerica del solver (coeficientes/intercepto/
#   predicciones vs R) -- requiere comparacion con R fuera de esta fase.
#
# NO integra ENMevaluate. NO modifica feature_generation. backend default = sklearn.

import numpy as np
import pytest
from pathlib import Path

from pyenmeval.maxnet_model import MaxNetModel
from pyenmeval._glmnet_l1_cd import (
    make_maxnet_lambda_grid,
    maxnet_default_weights,
    normalize_penalty_factors,
)

FIX = Path("tests/fixtures/phase36_4")

# Referencias R de la traza H
R_NLAMBDA = 200
R_LAMBDA_MAX = 1.3813460799074375
R_LAMBDA_MIN = 0.00013813460799074376
R_VP0 = 0.950540367242377


def _load_H():
    reg = np.loadtxt(FIX / "H_reg.csv")
    p = np.loadtxt(FIX / "H_p.csv")
    w = np.loadtxt(FIX / "H_w.csv")
    lam = np.loadtxt(FIX / "H_lambda.csv")
    X = np.load(FIX / "ref_grad_l145.npz", allow_pickle=True)["X"]
    return reg, p, w, lam, X


class TestMaxnetDefaultWeights:
    def test_matches_H_w(self):
        _, p, w, _, _ = _load_H()
        assert np.array_equal(maxnet_default_weights(p), w)

    def test_formula_presence1_background100(self):
        p = np.array([1.0, 0.0, 1.0, 0.0])
        assert np.array_equal(
            maxnet_default_weights(p), np.array([1.0, 100.0, 1.0, 100.0])
        )

    def test_custom_ratio(self):
        p = np.array([1.0, 0.0])
        assert np.array_equal(
            maxnet_default_weights(p, background_ratio=10.0), np.array([1.0, 10.0])
        )

    def test_non_binary_raises(self):
        with pytest.raises(ValueError):
            maxnet_default_weights(np.array([0.0, 0.5, 1.0]))

    def test_non_positive_ratio_raises(self):
        with pytest.raises(ValueError):
            maxnet_default_weights(np.array([0.0, 1.0]), background_ratio=0.0)

    def test_empty_raises(self):
        with pytest.raises(ValueError):
            maxnet_default_weights(np.array([]))


class TestPenaltyNormalization:
    def test_vp0_matches_R(self):
        reg, _, _, _, X = _load_H()
        pcol = X.shape[1]
        vp = normalize_penalty_factors(reg, pcol)
        assert vp[0] == pytest.approx(R_VP0, rel=1e-15)


@pytest.fixture(scope="module")
def fitted_H():
    # Un unico fit completo del camino H (200 lambdas) para toda la clase.
    reg, p, w, lam, X = _load_H()
    m = MaxNetModel(solver="glmnet")
    m.fit(X, p, penalty_factor=reg, maxnet_grid=True)
    return m


class TestMaxNetModelGridPath:
    def test_fit_builds_maxnet_grid_bit_exact(self, fitted_H):
        reg, p, _, lam, _ = _load_H()
        lams = np.array([r.lam for r in fitted_H.backend_.lambda_records_])
        assert lams.shape == (R_NLAMBDA,)
        assert np.max(np.abs(lams - lam)) == 0.0

    def test_selection_is_last_point(self, fitted_H):
        b = fitted_H.backend_
        recs = b.lambda_records_
        assert b.selected_lambda_index_ == len(recs) - 1
        assert b.selected_lambda_ == recs[-1].lam
        assert np.array_equal(np.asarray(fitted_H.coef_), recs[-1].beta_final)
        assert fitted_H.intercept_ == recs[-1].b0_final

    def test_coef_intercept_shapes(self, fitted_H):
        assert np.shape(fitted_H.coef_) == (196,)
        assert np.shape(fitted_H.intercept_) == ()

    def test_predict_proba_finite_1d(self, fitted_H):
        _, _, _, _, X = _load_H()
        proba = fitted_H.predict_proba(X)
        assert proba.shape == (X.shape[0],)
        assert np.isfinite(proba).all()

    def test_explicit_lambdas_override(self):
        reg, p, _, _, X = _load_H()
        explicit = np.logspace(-2, -5, 4)
        m = MaxNetModel(solver="glmnet").fit(X, p, lambdas=explicit)
        lams = np.array([r.lam for r in m.backend_.lambda_records_])
        assert lams.shape == (4,)
        assert np.max(np.abs(lams - explicit)) == 0.0
        assert m.backend_.selected_lambda_index_ == 3

    def test_non_binary_y_without_lambdas_raises(self):
        X = np.random.default_rng(0).normal(size=(10, 3))
        y = np.linspace(0.1, 1.0, 10)
        m = MaxNetModel(solver="glmnet")
        with pytest.raises(ValueError):
            m.fit(X, y)

    def test_penalty_factor_without_maxnet_grid_still_raises(self):
        # REGRESION 36.5-B corregida: penalty_factor por si solo NO activa la
        # generacion de la rejilla. Sin maxnet_grid=True y sin lambdas, debe
        # lanzarse el ValueError del contrato 36.5-A (decision explicita).
        reg, p, _, _, X = _load_H()
        m = MaxNetModel(solver="glmnet")
        with pytest.raises(ValueError):
            m.fit(X, p, penalty_factor=reg)

    def test_maxnet_grid_activation_builds_grid(self):
        # Activacion EXPLICITA: con maxnet_grid=True + penalty_factor + y binario
        # se genera la rejilla; el punto seleccionado es el ultimo.
        reg, p, _, lam, X = _load_H()
        m = MaxNetModel(solver="glmnet").fit(
            X, p, penalty_factor=reg, maxnet_grid=True
        )
        lams = np.array([r.lam for r in m.backend_.lambda_records_])
        assert lams.shape == (R_NLAMBDA,)
        assert m.backend_.selected_lambda_index_ == R_NLAMBDA - 1


class TestMakeMaxnetLambdaGrid:
    def test_bit_exact_vs_H(self):
        reg, p, w, lam, _ = _load_H()
        grid = make_maxnet_lambda_grid(reg, p)
        assert grid.shape == (R_NLAMBDA,)
        assert np.max(np.abs(grid - lam)) == 0.0

    def test_descending(self):
        reg, p, _, _, _ = _load_H()
        grid = make_maxnet_lambda_grid(reg, p)
        assert np.all(np.diff(grid) < 0.0)

    def test_extremes(self):
        reg, p, _, lam, _ = _load_H()
        grid = make_maxnet_lambda_grid(reg, p)
        assert grid[0] == lam[0]
        assert grid[-1] == lam[-1]
        assert grid[0] == pytest.approx(R_LAMBDA_MAX, rel=1e-12)
        assert grid[-1] == pytest.approx(R_LAMBDA_MIN, rel=1e-12)

    def test_geometric_ratio_constant(self):
        reg, p, _, _, _ = _load_H()
        grid = make_maxnet_lambda_grid(reg, p)
        ratios = grid[:-1] / grid[1:]
        assert np.allclose(ratios, ratios[0], rtol=1e-12, atol=0.0)

    def test_scale_mean_reg_times_p_over_w(self):
        reg, p, w, _, _ = _load_H()
        geo = 10.0 ** np.linspace(4.0, 0.0, R_NLAMBDA)
        scale = reg.mean() * (p.sum() / w.sum())
        manual = geo * scale
        grid = make_maxnet_lambda_grid(reg, p)
        assert np.max(np.abs(grid - manual)) == 0.0

    def test_custom_nlambda(self):
        reg, p, _, _, _ = _load_H()
        grid = make_maxnet_lambda_grid(reg, p, nlambda=50)
        assert grid.shape == (50,)
        assert grid[0] == pytest.approx(R_LAMBDA_MAX, rel=1e-12)

    def test_explicit_weights(self):
        reg, p, _, _, _ = _load_H()
        w2 = np.full_like(p, 10.0)
        grid = make_maxnet_lambda_grid(reg, p, weights=w2)
        scale = reg.mean() * (p.sum() / w2.sum())
        assert grid[0] == pytest.approx(1e4 * scale, rel=1e-12)

    def test_empty_reg_raises(self):
        with pytest.raises(ValueError):
            make_maxnet_lambda_grid(np.array([]), np.array([0.0, 1.0]))

    def test_negative_reg_raises(self):
        with pytest.raises(ValueError):
            make_maxnet_lambda_grid(np.array([-1.0, 1.0]), np.array([0.0, 1.0]))

    def test_non_binary_p_raises(self):
        with pytest.raises(ValueError):
            make_maxnet_lambda_grid(np.array([1.0, 1.0]), np.array([0.0, 0.3]))

    def test_nlambda_too_small_raises(self):
        reg, p, _, _, _ = _load_H()
        with pytest.raises(ValueError):
            make_maxnet_lambda_grid(reg, p, nlambda=1)

    def test_weights_size_mismatch_raises(self):
        reg, p, _, _, _ = _load_H()
        with pytest.raises(ValueError):
            make_maxnet_lambda_grid(reg, p, weights=np.ones(5))

    def test_zero_sum_weights_raises(self):
        reg, p, _, _, _ = _load_H()
        with pytest.raises(ValueError):
            make_maxnet_lambda_grid(reg, p, weights=np.zeros_like(p))
