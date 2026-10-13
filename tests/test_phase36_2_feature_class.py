# tests/test_phase36_2_feature_class.py
# FASE 36.2: ENMevaluate -> feature_class -> feature_generation -> design
# matrix -> LogisticRegression existente. Instrumenta el learner REAL.
import numpy as np
import pandas as pd
import pytest

import pyenmeval.enmevaluate as enm_mod
import pyenmeval.maxnet_model as maxnet_mod
from pyenmeval.enmevaluate import ENMevaluate
from pyenmeval.feature_generation import (
    fit_feature_schema,
    generate_features_transform,
)


PRES = np.array([[0, 10], [1, 20], [2, 30], [3, 40], [4, 50]], dtype=float)
BG = np.array(
    [
        [0.5, 15],
        [1.5, 25],
        [2.5, 35],
        [3.5, 45],
        [4.5, 55],
        [1.0, 30],
        [2.0, 40],
        [3.0, 20],
    ],
    dtype=float,
)
RAW_ALL = np.vstack([PRES, BG])  # [13, 2]


def _make_occ(n=5):
    return pd.DataFrame({"lon": np.arange(n, dtype=float), "lat": np.arange(n, dtype=float)})


def _instrument_fit(monkeypatch):
    captured = {}
    Orig = enm_mod.LogisticRegression

    class SpyLogReg(Orig):
        def fit(self, X, y, *a, **k):
            captured["X_shape"] = tuple(np.asarray(X).shape)
            captured["X"] = np.array(X, dtype=float)
            captured["y_shape"] = tuple(np.asarray(y).shape)
            captured["solver"] = self.solver
            captured["max_iter"] = self.max_iter
            return super().fit(X, y, *a, **k)

    # FASE 36.3: el learner real puede instanciarse desde enmevaluate (rama
    # cruda) o desde maxnet_model (backend_ de MaxNetModel); se instrumenta
    # ambos puntos de creacion del LogisticRegression real.
    monkeypatch.setattr(enm_mod, "LogisticRegression", SpyLogReg)
    monkeypatch.setattr(maxnet_mod, "LogisticRegression", SpyLogReg)
    return captured


def _run_train(feature_class, monkeypatch=None):
    cap = _instrument_fit(monkeypatch) if monkeypatch is not None else None
    ev = ENMevaluate(_make_occ(), PRES, BG, k=2, seed=42, feature_class=feature_class)
    ev.run_kfold()
    return ev, cap


# 1-3: feature_class produce las columnas esperadas.
@pytest.mark.parametrize("fc,ncols", [("L", 2), ("LQ", 4), ("LQH", 200)])
def test_feature_class_columns(fc, ncols):
    ev = ENMevaluate(_make_occ(), PRES, BG, k=2, seed=42, feature_class=fc)
    ev.run_kfold()
    assert ev.feature_schema_ is not None
    assert len(ev.feature_names_) == ncols
    assert len(ev.feature_schema_["feature_names"]) == ncols


def test_feature_class_L():
    ev = ENMevaluate(_make_occ(), PRES, BG, k=2, seed=42, feature_class="L")
    ev.run_kfold()
    assert ev.feature_names_ == ["var0", "var1"]


def test_feature_class_LQ():
    ev = ENMevaluate(_make_occ(), PRES, BG, k=2, seed=42, feature_class="LQ")
    ev.run_kfold()
    assert ev.feature_names_ == ["var0", "var1", "I(var0^2)", "I(var1^2)"]


def test_feature_class_LQH():
    ev = ENMevaluate(_make_occ(), PRES, BG, k=2, seed=42, feature_class="LQH")
    ev.run_kfold()
    assert len(ev.feature_names_) == 200
    assert ev.feature_names_[:4] == ["var0", "var1", "I(var0^2)", "I(var1^2)"]
    assert all(n.startswith("hinge(") for n in ev.feature_names_[4:])
    # duplicate hinge conservado: 49 lh + 49 rh por variable -> 196 + l/q
    assert len(ev.feature_names_) == 200
    # Los nemonicos son unicos: se permiten repetidos derivados de
    # ranges de entrenamiento (hinge que toca min/max exacto).
    assert len(set(ev.feature_names_)) == 198


# 4: feature_class invalido produce error claro.
def test_invalid_feature_class():
    with pytest.raises(ValueError, match="Invalid feature_class"):
        ENMevaluate(_make_occ(), PRES, BG, feature_class="XYZ")


# 5-7: el learner REAL recibe esas matrices (instrumentacion, no generate_features).
def test_model_receives_L_matrix(monkeypatch):
    ev, cap = _run_train("L", monkeypatch)
    assert cap["X_shape"][1] == 2
    assert cap["solver"] == "liblinear" and cap["max_iter"] == 2000
    Xe, _ = generate_features_transform(RAW_ALL, ev.feature_schema_)
    assert cap["X_shape"][1] == Xe.shape[1] == 2


def test_model_receives_LQ_matrix(monkeypatch):
    ev, cap = _run_train("LQ", monkeypatch)
    assert cap["X_shape"][1] == 4
    Xe, _ = generate_features_transform(RAW_ALL, ev.feature_schema_)
    assert Xe.shape[1] == 4


def test_model_receives_LQH_matrix(monkeypatch):
    ev, cap = _run_train("LQH", monkeypatch)
    assert cap["X_shape"][1] == 200
    assert ev.feature_schema_ is not None


# 8: prediction reutiliza el schema de training (knots NO recalculados).
def test_prediction_reuses_training_schema(monkeypatch):
    ev = ENMevaluate(_make_occ(), PRES, BG, k=2, seed=42, feature_class="LQH")
    ev.run_kfold()
    schema_train = ev.feature_schema_
    assert schema_train is not None
    knots_before = {k: np.array(v) for k, v in schema_train["knots"].items()}

    X_new = np.array([[10.0, 100.0], [-5.0, -10.0], [2.0, 30.0]])
    seen = {}
    orig = enm_mod.generate_features_transform

    def spy(raw, schema):
        seen["same_object"] = schema is schema_train
        seen["knots_equal"] = all(
            np.array_equal(np.asarray(schema["knots"][k]), knots_before[k])
            for k in knots_before
        )
        return orig(raw, schema)

    monkeypatch.setattr(enm_mod, "generate_features_transform", spy)
    p1 = ev.predict_proba(X_new)
    assert seen["same_object"] is True
    assert seen["knots_equal"] is True
    # El schema no cambio tras predecir.
    assert all(
        np.array_equal(np.asarray(schema_train["knots"][k]), knots_before[k])
        for k in knots_before
    )
    # Coherencia: predecir dos veces da lo mismo y coincide con transform manual.
    monkeypatch.setattr(enm_mod, "generate_features_transform", orig)
    p2 = ev.predict_proba(X_new)
    np.testing.assert_allclose(p1, p2)
    Xe, names = generate_features_transform(X_new, schema_train)
    assert names == schema_train["feature_names"]
    # MaxNetModel.predict_proba devuelve P(clase=1) 1-D directamente.
    np.testing.assert_allclose(ev.model.predict_proba(Xe), p2)


def test_backward_compatibility_default_is_raw(monkeypatch):
    cap = _instrument_fit(monkeypatch)
    ev = ENMevaluate(_make_occ(), PRES, BG, k=2, seed=42)  # sin feature_class
    assert ev.feature_class is None
    ev.run_kfold()
    assert ev.feature_schema_ is None
    # raw shape [13,2]: X_all en run_kfold = vstack(PRES, BG)
    assert RAW_ALL.shape == (13, 2)
    # el learner en el fold training recibe exactamente las 2 variables crudas
    assert cap["X_shape"][1] == 2
