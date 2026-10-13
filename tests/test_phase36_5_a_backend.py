# tests/test_phase36_5_a_backend.py
# FASE 36.5-A: backend experimental optativo GlmnetL1CD en MaxNetModel.
#
# Regla de fase:
#   El backend predeterminado DEBE seguir siendo sklearn LogisticRegression.
#   El backend solver="glmnet" es EXPERIMENTAL y NO se declara equivalente a
#   maxnet/glmnet. La politica de lambda NO se define aqui (NOT_CONFIRMED,
#   reservada para FASE 36.5-B): el backend glmnet exige lambdas explicitos.
#
# NO se integra ENMevaluate en esta fase. Estos tests son de la capa MaxNetModel.

import numpy as np
import pytest

from pyenmeval.maxnet_model import MaxNetModel
from pyenmeval._glmnet_l1_cd import GlmnetL1CD
from sklearn.linear_model import LogisticRegression


def _make_binary(n=24, p=4, seed=0):
    """Dataset binario reproducible, no perfectamente separable."""
    rng = np.random.default_rng(seed)
    X = rng.normal(size=(n, p))
    beta = np.array([1.5, -1.0, 0.7, 0.0])[:p]
    eta = 0.3 + X @ beta
    y = (rng.uniform(size=n) < 1.0 / (1.0 + np.exp(-eta))).astype(float)
    return X, y


# ---------------------------------------------------------------------------
# Backend predeterminado preservado (FASE 36.3 contract intacto)
# ---------------------------------------------------------------------------
class TestDefaultBackendPreserved:
    def test_default_uses_logistic_regression(self):
        m = MaxNetModel()
        assert type(m.backend_).__name__ == "LogisticRegression"
        assert m.backend_.solver == "liblinear"
        assert m.backend_.max_iter == 2000
        assert m.solver == "sklearn"

    def test_explicit_sklearn_solver_identical(self):
        m = MaxNetModel(solver="sklearn")
        assert type(m.backend_).__name__ == "LogisticRegression"
        assert m.backend_.solver == "liblinear"

    def test_explicit_backend_object_has_priority(self):
        # FASE 36.3: backend explicito tiene prioridad aunque se pida glmnet.
        custom = LogisticRegression(solver="liblinear", max_iter=2000)
        m = MaxNetModel(backend=custom, solver="glmnet")
        assert m.backend_ is custom
        assert m._is_glmnet() is False

    def test_invalid_solver_raises(self):
        with pytest.raises(ValueError):
            MaxNetModel(solver="nope")

    def test_sklearn_fit_predict_proba_shape(self):
        X, y = _make_binary()
        m = MaxNetModel().fit(X, y)
        proba = m.predict_proba(X)
        assert proba.shape == (X.shape[0],)
        assert np.isfinite(proba).all()
        assert ((proba >= 0.0) & (proba <= 1.0)).all()

    def test_sklearn_coef_intercept_shapes(self):
        X, y = _make_binary()
        m = MaxNetModel().fit(X, y)
        # sklearn: coef_ (1, p), intercept_ (1,)
        assert np.shape(m.coef_) == (1, X.shape[1])
        assert np.shape(m.intercept_) == (1,)


# ---------------------------------------------------------------------------
# Backend experimental glmnet (opt-in)
# ---------------------------------------------------------------------------
class TestGlmnetBackendOptIn:
    def test_glmnet_solver_instantiates_glmnetl1cd(self):
        m = MaxNetModel(solver="glmnet")
        assert isinstance(m.backend_, GlmnetL1CD)
        assert m.solver == "glmnet"
        assert m._is_glmnet() is True

    def test_glmnet_without_lambdas_raises_explicit_error(self):
        # NO se inventa rejilla: sin lambdas -> error explicito.
        X, y = _make_binary()
        m = MaxNetModel(solver="glmnet")
        with pytest.raises(ValueError) as e:
            m.fit(X, y)
        msg = str(e.value)
        assert "lambdas" in msg
        assert "NOT_CONFIRMED" in msg

    def test_glmnet_empty_lambdas_raises(self):
        X, y = _make_binary()
        m = MaxNetModel(solver="glmnet")
        with pytest.raises(ValueError):
            m.fit(X, y, lambdas=[])

    def test_glmnet_fit_predict_proba_shape_finite(self):
        X, y = _make_binary()
        lams = np.logspace(-1.0, -4.0, 5)
        m = MaxNetModel(solver="glmnet").fit(X, y, lambdas=lams)
        proba = m.predict_proba(X)
        assert proba.shape == (X.shape[0],)  # 1-D
        assert np.isfinite(proba).all()
        assert ((proba >= 0.0) & (proba <= 1.0)).all()

    def test_glmnet_predict_returns_binary(self):
        X, y = _make_binary()
        lams = np.logspace(-1.0, -4.0, 5)
        m = MaxNetModel(solver="glmnet").fit(X, y, lambdas=lams)
        pred = m.predict(X)
        assert pred.shape == (X.shape[0],)
        assert set(np.unique(pred)) <= {0.0, 1.0}

    def test_glmnet_coef_intercept_shapes(self):
        X, y = _make_binary()
        lams = np.logspace(-1.0, -4.0, 5)
        m = MaxNetModel(solver="glmnet").fit(X, y, lambdas=lams)
        # GlmnetL1CD: coef_ 1-D (p,), intercept_ escalar
        assert np.shape(m.coef_) == (X.shape[1],)
        assert np.shape(m.intercept_) == ()

    def test_glmnet_n_features_in_set(self):
        X, y = _make_binary()
        lams = np.logspace(-1.0, -4.0, 5)
        m = MaxNetModel(solver="glmnet").fit(X, y, lambdas=lams)
        assert m.n_features_in_ == X.shape[1]
        assert m.feature_names_ is not None
        assert len(m.feature_names_) == X.shape[1]

    def test_glmnet_determinism(self):
        X, y = _make_binary()
        lams = np.logspace(-1.0, -4.0, 5)
        m = MaxNetModel(solver="glmnet").fit(X, y, lambdas=lams)
        p1 = m.predict_proba(X)
        p2 = m.predict_proba(X)
        assert np.array_equal(p1, p2)

    def test_glmnet_sample_weight_supported(self):
        X, y = _make_binary()
        lams = np.logspace(-1.0, -4.0, 5)
        sw = np.linspace(0.5, 1.5, X.shape[0])
        m = MaxNetModel(solver="glmnet").fit(X, y, sample_weight=sw, lambdas=lams)
        proba = m.predict_proba(X)
        assert proba.shape == (X.shape[0],)
        assert np.isfinite(proba).all()


# ---------------------------------------------------------------------------
# Compatibilidad de la ruta de produccion / errores
# ---------------------------------------------------------------------------
class TestCompatibilityAndErrors:
    def test_predict_proba_feature_mismatch_raises(self):
        X, y = _make_binary()
        m = MaxNetModel().fit(X, y)
        with pytest.raises(ValueError):
            m.predict_proba(np.zeros((2, X.shape[1] + 3)))

    def test_repr_contains_solver(self):
        m = MaxNetModel(solver="glmnet")
        assert "solver=glmnet" in repr(m)
        assert "solver=sklearn" in repr(MaxNetModel())

    def test_get_params_includes_solver(self):
        m = MaxNetModel(solver="glmnet")
        assert m.get_params()["solver"] == "glmnet"

