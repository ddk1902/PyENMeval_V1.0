# tests/test_phase36_3_maxnet_model.py
# FASE 36.3: pruebas arquitectónicas de la capa MaxNetModel.
#
# Regla de fase:
#   "MaxNetModel utiliza LogisticRegression temporal"
# NO es:
#   "PyENMeval reproduce maxnet"
#
# Todos los tests de esta fase válidamente deben probar la existencia de la
# abstracción y el flujo arquitectónico, NO la homologación matemática de
# MaxNet/glmnet.

import numpy as np
import pandas as pd
import pytest

from pyenmeval.maxnet_model import MaxNetModel

from pyenmeval.enmevaluate import ENMevaluate


def _make_evaluator(feature_class, seed=42):
    occ = np.array([[0.0, 10.0], [1.0, 20.0], [2.0, 30.0], [3.0, 40.0], [4.0, 50.0]])
    bg = np.array(
        [
            [0.1, 10.1],
            [0.2, 20.2],
            [0.3, 30.3],
            [0.4, 40.4],
            [0.5, 50.5],
            [0.6, 60.6],
            [0.7, 70.7],
            [0.8, 80.8],
        ]
    )
    occ_df = pd.DataFrame(
        np.hstack([occ, np.zeros((occ.shape[0], 2))]), columns=["lon", "lat", "x1", "x2"]
    )
    bg_df = pd.DataFrame(bg, columns=["x1", "x2"])
    env_values = np.vstack([occ, bg])[:5]
    bg_values = np.vstack([occ, bg])[5:]
    return ENMevaluate(occ_df, env_values, bg_df, feature_class=feature_class)


class TestMaxNetModelInstantiation:
    def test_can_create(self):
        model = MaxNetModel()
        assert model is not None
        assert model.backend_ is not None

    def test_backends_uses_logistic_regression_temporarily(self):
        model = MaxNetModel()
        assert type(model.backend_).__name__ == "LogisticRegression"
        assert model.backend_.solver == "liblinear"
        assert model.backend_.max_iter == 2000

    def test_can_pass_backend(self):
        from sklearn.linear_model import LogisticRegression

        custom = LogisticRegression(solver="liblinear", max_iter=2000)
        model = MaxNetModel(backend=custom)
        assert model.backend_ is custom


class TestMaxNetModelFitPredict:
    def test_fit(self):
        X = np.array([[0.0, 1.0], [1.0, 0.0], [2.0, 2.0], [3.0, 3.0]])
        y = np.array([0.0, 0.0, 1.0, 1.0])
        model = MaxNetModel()
        model.fit(X, y)
        assert model.n_features_in_ == X.shape[1]
        assert model.feature_names_ is not None

    def test_predict_proba(self):
        X = np.array([[0.0, 1.0], [1.0, 0.0]])
        y = np.array([0.0, 1.0])
        model = MaxNetModel().fit(X, y)
        proba = model.predict_proba(X)
        assert proba.shape == (X.shape[0],)
        assert np.isfinite(proba).all()

    def test_predict(self):
        X = np.array([[0.0, 1.0], [1.0, 0.0]])
        y = np.array([0.0, 1.0])
        model = MaxNetModel().fit(X, y)
        pred = model.predict(X)
        assert pred.shape == (X.shape[0],)
        assert set(np.unique(pred)) <= {0.0, 1.0}

    def test_feature_names_preserved(self):
        X = np.array([[0.0, 1.0], [1.0, 0.0]])
        y = np.array([0.0, 1.0])
        model = MaxNetModel()
        model.fit(X, y)
        # No se ordenan ni eliminan columnas: respecta la entrada.
        assert model.feature_names_ is not None
        assert len(model.feature_names_) == X.shape[1]


class TestENMevaluateMaxNetModelIntegration:
    @pytest.mark.parametrize(
        "feature_class, expected_n_features",
        [("L", 2), ("LQ", 4), ("LQH", 200)],
    )
    def test_uses_maxnet_model_and_backend_shape(self, feature_class, expected_n_features):
        ev = _make_evaluator(feature_class)
        # Configuramos un dataset pequeño y reproducido para evitar dependencias
        # de ficheros de raster reales.
        ev.seed = 42
        ev.run_kfold()
        # La abstracción introducida en 36.3 es MaxNetModel.
        assert ev.model is not None
        assert isinstance(ev.model, MaxNetModel)
        assert ev.model.n_features_in_ == expected_n_features

    def test_uses_maxnet_model_for_prediction(self):
        ev = _make_evaluator("LQ")
        ev.seed = 42
        ev.run_kfold()
        assert ev.model is not None
        assert isinstance(ev.model, MaxNetModel)
        env_new = np.array([[0.5, 0.5]])
        proba = ev.predict_proba(env_new)
        assert np.isfinite(proba).all()
