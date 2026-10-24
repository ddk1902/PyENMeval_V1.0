"""
Pruebas de integracion de los componentes MaxNet validados contra R v0.1.4.

Fija el comportamiento de ``addsamplestobackground`` y de ``predict.maxnet``
tal como los devuelve MaxNet R, usando referencias exportadas por R real a
``.audit_r/`` (maxnet v0.1.4 + glmnet 4.1.10 sobre R 4.4.2, semilla 42,
8 presencias / 30 backgrounds / 2 variables).

NO se toca ``maxnet_model.py``: estos tests ejercitan ``pyenmeval.maxnet_r``,
la via de integracion paralela.
"""

import os

import numpy as np
import pandas as pd
import pytest

from pyenmeval._maxnet_background import preparar_maxnet
from pyenmeval._maxnet_predict import indices_activos
from pyenmeval._maxnet_reg import compute_penalty_factors
from pyenmeval.maxnet_model import build_features
from pyenmeval.maxnet_r import MaxNetR

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUDIT = os.path.join(RAIZ, ".audit_r")


def _disponible(nombre):
    return os.path.exists(os.path.join(AUDIT, nombre))


def _cargar(nombre):
    return pd.read_csv(os.path.join(AUDIT, nombre)).values.ravel()


requiere_r = pytest.mark.skipif(
    not _disponible("XB.csv"),
    reason="Faltan las referencias de R en .audit_r/.",
)


@pytest.fixture(scope="module")
def datos():
    X = pd.read_csv(os.path.join(AUDIT, "XB.csv")).values
    p = pd.read_csv(os.path.join(AUDIT, "pB.csv")).values.ravel()
    return X, p


@pytest.fixture(scope="module")
def datos_prediccion():
    X = pd.read_csv(os.path.join(AUDIT, "XB.csv")).values
    p = pd.read_csv(os.path.join(AUDIT, "pB.csv")).values.ravel()
    newdata = pd.read_csv(os.path.join(AUDIT, "newC.csv")).values
    return X, p, newdata


# betas que produjo MaxNet R, para aislar la PREDICCION del solver.
BETA_R = {"F": 0.612885114283264, "T": 0.269063451505693}
ALPHA_R = {"F": -3.727573417531, "T": -3.78462583845074}
ENTROPY_R = {"F": 3.38640463094111, "T": 3.63483914366009}


# ==========================================================================
# TEST B -- addsamplestobackground
# ==========================================================================
@requiere_r
@pytest.mark.parametrize("flag", [False, True])
def test_b_conteos_y_orden_coinciden_con_r(datos, flag):
    """Filas, p, weights y orden deben coincidir EXACTAMENTE con R."""
    X, p = datos
    tag = "T" if flag else "F"

    prep = preparar_maxnet(X, p, flag)
    p_r = _cargar("pB_%s.csv" % tag)
    w_r = _cargar("wB_%s.csv" % tag)
    X_r = pd.read_csv(os.path.join(AUDIT, "XB_%s.csv" % tag)).values

    assert prep.n_total == len(p_r)
    assert prep.n_pres == int(np.count_nonzero(p_r == 1))
    assert prep.n_background == int(np.count_nonzero(p_r == 0))
    assert prep.n_anadidas == len(p_r) - len(p)

    # p y weights identicos, elemento a elemento.
    assert np.array_equal(prep.p, p_r)
    assert np.array_equal(prep.weights, w_r)

    # Orden: filas originales intactas y anadidas AL FINAL.
    assert np.array_equal(prep.X[:len(p)], X)
    assert np.array_equal(prep.X, X_r)


@requiere_r
@pytest.mark.parametrize("flag", [False, True])
def test_b_sum_p_no_cambia_y_sum_pesos_sube_100_por_anadida(datos, flag):
    X, p = datos
    prep = preparar_maxnet(X, p, flag)

    assert prep.sum_p == float(np.sum(p)), "sum(p) no debe cambiar"
    esperado = (np.sum(p) + (len(p) - np.sum(p)) * 100.0
                + 100.0 * prep.n_anadidas)
    assert prep.sum_weights == pytest.approx(esperado, abs=0, rel=0)


@requiere_r
@pytest.mark.parametrize("flag", [False, True])
def test_b_trayectoria_lambda_coincide_con_r(datos, flag):
    """lambda = 10^s * mean(reg) * sum(p)/sum(weights), 200 valores."""
    X, p = datos
    tag = "T" if flag else "F"

    prep = preparar_maxnet(X, p, flag)
    mm = build_features(prep.X, "L", clamp=False, nknots=50)
    reg = compute_penalty_factors(
        mm, prep.p, feature_class="L", n_vars=prep.X.shape[1], nknots=50
    )
    lam = ((10.0 ** np.linspace(4, 0, 200)) * reg.mean()
           * prep.sum_p / prep.sum_weights)
    lam_r = _cargar("lamB_%s.csv" % tag)

    assert lam.shape == (200,)
    assert np.max(np.abs(lam - lam_r)) < 1e-12


# ==========================================================================
# TEST C -- predict.maxnet
# ==========================================================================
def _modelo_con_betas_de_r(X, p, flag, beta_valor, indice=1):
    """Ajusta MaxNetR y sustituye beta por el de R.

    Aislar la PREDICCION del SOLVER: si los coeficientes no coinciden, la
    diferencia mide al solver y no a ``predict.maxnet``.
    """
    m = MaxNetR("L", addsamplestobackground=flag).fit(X, p)
    beta = np.zeros(X.shape[1])
    beta[indice] = beta_valor
    m.beta_full = beta
    mm = m._construir_features(m.prep.X, clamp=False)
    m._construir_predictor(mm, m.prep.p)
    return m


@requiere_r
@pytest.mark.parametrize("flag", [False, True])
def test_c_alpha_y_entropy_coinciden_con_r(datos_prediccion, flag):
    X, p, _ = datos_prediccion
    tag = "T" if flag else "F"
    m = _modelo_con_betas_de_r(X, p, flag, BETA_R[tag])
    assert m.alpha == pytest.approx(ALPHA_R[tag], abs=1e-12)
    assert m.entropy == pytest.approx(ENTROPY_R[tag], abs=1e-12)


@requiere_r
@pytest.mark.parametrize("flag", [False, True])
@pytest.mark.parametrize("tipo", ["link", "exponential", "cloglog", "logistic"])
def test_c_cuatro_salidas_coinciden_con_r(datos_prediccion, flag, tipo):
    """Las 4 salidas de ``predict.maxnet`` con clamp, incluido fuera de rango."""
    X, p, newdata = datos_prediccion
    tag = "T" if flag else "F"

    m = _modelo_con_betas_de_r(X, p, flag, BETA_R[tag])
    v = m.predict(newdata, type=tipo)
    v_r = _cargar("predC_%s_%s.csv" % (tag, tipo))

    assert v.shape == v_r.shape
    assert np.max(np.abs(v - v_r)) < 1e-12


@requiere_r
def test_c_alpha_no_es_el_intercepto_a0(datos_prediccion):
    """``alpha`` (normalizacion de background) != ``a0`` (glmnet)."""
    X, p, _ = datos_prediccion
    m = _modelo_con_betas_de_r(X, p, False, BETA_R["F"])
    assert abs(m.alpha - m.a0) > 1e-6


@requiere_r
def test_c_predict_sin_clamp_difiere_dentro_del_rango(datos_prediccion):
    """Sin clamp, el punto fuera de rango debe diferir del recortado."""
    X, p, newdata = datos_prediccion
    m = _modelo_con_betas_de_r(X, p, False, BETA_R["F"])
    con = m.predict(newdata, type="link", clamp=True)
    sin = m.predict(newdata, type="link", clamp=False)
    assert not np.allclose(con, sin)


# ==========================================================================
# TEST D -- flujo combinado
# ==========================================================================
@requiere_r
@pytest.mark.parametrize("flag", [False, True])
def test_d_flujo_completo_estructura_consistente(datos, flag):
    """datos -> background -> features -> reg -> lambda -> beta -> alpha -> pred."""
    X, p = datos
    m = MaxNetR("L", addsamplestobackground=flag).fit(X, p)

    assert m.prep.sum_p == 8
    assert m.prep.n_anadidas == (8 if flag else 0)

    # reg: una entrada por columna de la matriz de diseno, todas positivas.
    mm = m._construir_features(m.prep.X, clamp=False)
    assert m.reg_.shape == (mm.shape[1],)
    assert np.all(m.reg_ > 0)

    # betas: convencion maxnet (solo no nulos) y alpha/entropy finitos.
    assert m.betas.size == m.get_num_parameters()
    assert np.isfinite(m.alpha) and np.isfinite(m.entropy)

    # alpha normaliza el background: alpha = -log(sum(exp(X_bg beta))).
    mm_bg = mm[m.prep.p == 0][:, m.support]
    assert m.alpha == pytest.approx(
        -np.log(np.exp(mm_bg @ m.betas).sum()), abs=1e-10
    )

    # Predicciones finitas y coherentes con link.
    link = m.predict(X, type="link")
    assert np.all(np.isfinite(link))
    assert np.allclose(m.predict(X, type="exponential"), np.exp(link))


def test_d_indices_activos_son_exactos():
    """``indices_activos`` localiza los no nulos, no las Primeras N."""
    beta = np.array([0.0, 2.5, 0.0, -1.0])
    assert np.array_equal(indices_activos(beta), np.array([1, 3]))


def test_d_predictor_rechaza_indices_incoherentes():
    from pyenmeval._maxnet_predict import ModeloMaxNetPredict

    with pytest.raises(ValueError, match="1 a 1"):
        ModeloMaxNetPredict(beta=np.array([1.0, 2.0]), alpha=0.0,
                            entropy=0.0, indices=np.array([0]))


def test_d_maxnet_r_exige_fit_antes_de_predecir(datos):
    X, p = datos
    m = MaxNetR("L")
    with pytest.raises(RuntimeError, match="no ha sido ajustado"):
        m.predict(X)
    with pytest.raises(RuntimeError, match="no ha sido ajustado"):
        m.get_num_parameters()


def test_d_solver_desconocido_es_error_explicito(datos):
    X, p = datos
    with pytest.raises(ValueError, match="sklearn"):
        MaxNetR("L", solver="inexistente").fit(X, p)


@requiere_r
def test_b_true_agrega_mas_peso_que_false(datos):
    """``sum(weights)`` crece exactamente 100 por fila anadida."""
    X, p = datos
    sin = preparar_maxnet(X, p, False)
    con = preparar_maxnet(X, p, True)
    assert con.sum_weights - sin.sum_weights == 100.0 * con.n_anadidas
