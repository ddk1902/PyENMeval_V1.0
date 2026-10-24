"""
Tests de ``_maxnet_thresholds`` contra MaxNet R v0.1.4.

CAUSA RAIZ QUE ESTOS TESTS FIJAN
---------------------------------
``thresholds.R`` escribe ``seq(min, max, length = nknots + 2)[2:nknots + 1]``.
En R, ``:`` tiene mas precedencia que ``+``, de modo que la expresion vale
``[(2:nknots) + 1]`` = ``3:(nknots+1)``, NO ``2:(nknots+1)``.

Consecuencia: ``thresholds(x, 50)`` produce **49** columnas, no 50, y el knot
interior mas bajo (``seq(...)[2]``) se descarta.

Estos tests comprueban la REPRODUCCION de ese comportamiento. No comprueban que
sea "correcto": comprueban que sea identico a ``maxnet`` v0.1.4, que es el
criterio de equivalencia de este motor.
"""

import os

import numpy as np
import pandas as pd
import pytest

from pyenmeval._maxnet_thresholds import (
    n_columnas_thresholds,
    thresholdval,
    thresholds,
    thresholds_knots,
)

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
AUDIT = os.path.join(RAIZ, ".audit_r")

requiere_r = pytest.mark.skipif(
    not os.path.exists(os.path.join(AUDIT, "th_sint_R.csv")),
    reason="Faltan las referencias de R en .audit_r/.",
)


def _r(nombre):
    return pd.read_csv(os.path.join(AUDIT, nombre)).values


# ==========================================================================
# ESTRUCTURA DE LA REGLA
# ==========================================================================
@pytest.mark.parametrize("nknots", [2, 3, 5, 10, 20, 50])
def test_numero_de_columnas_es_nknots_menos_uno(nknots):
    """La regla de MaxNet v0.1.4 es ``nknots - 1``, no ``nknots``."""
    x = np.linspace(0.0, 1.0, 7)
    assert thresholds(x, nknots).shape[1] == nknots - 1
    assert n_columnas_thresholds(nknots) == nknots - 1


def test_knots_descartan_el_indice_2():
    """El knot perdido es ``seq(...)[2]``: el interior mas bajo."""
    x = np.array([0.0, 1.0])
    completo = np.linspace(x.min(), x.max(), 52)
    k = thresholds_knots(x, 50)

    assert k.size == 49
    # El primero NO es seq(...)[2] sino seq(...)[3].
    assert k[0] == pytest.approx(completo[2])
    assert completo[1] not in k


def test_knots_son_interiores_nunca_min_ni_max():
    x = np.array([0.0, 1.0])
    k = thresholds_knots(x, 50)
    assert np.all(k > x.min())
    assert np.all(k < x.max())


def test_valores_constantes_no_revientan():
    """``thresholds`` solo compara; no divide por ``max - min``."""
    x = np.full(5, 2.0)
    assert thresholds(x, 50).shape == (5, 49)


# ==========================================================================
# CASO A -- sintetico
# ==========================================================================
@requiere_r
def test_caso_a_sintetico_coincide_con_r():
    x = pd.read_csv(os.path.join(AUDIT, "th_sint.csv")).values.ravel()
    r = _r("th_sint_R.csv")

    m = thresholds(x, 50)
    assert m.shape == r.shape
    assert np.max(np.abs(m - r)) == 0.0, "Debe ser EXACTO: son indicadores"


@requiere_r
def test_caso_a_knots_coinciden_con_r():
    """Los knots deben ser los de MaxNet: 49, empezando en ``seq(...)[3]``."""
    datos = pd.read_csv(os.path.join(AUDIT, "TX.csv"))
    k_r = _r("th_knots_a_R.csv").ravel()
    k = thresholds_knots(datos["a"].values, 50)

    assert k.size == k_r.size == 49
    assert np.max(np.abs(k - k_r)) < 1e-12


@requiere_r
def test_caso_a_el_knot_perdido_es_el_indice_2():
    """Prueba directa de la causa raiz, contra la referencia de R."""
    datos = pd.read_csv(os.path.join(AUDIT, "TX.csv"))
    completo = np.linspace(datos["a"].min(), datos["a"].max(), 52)
    k = thresholds_knots(datos["a"].values, 50)

    assert k[0] == pytest.approx(completo[2])   # seq(...)[3], 1-based
    assert completo[1] not in k                 # seq(...)[2] se pierde


# ==========================================================================
# CASO B -- predictores reales
# ==========================================================================
@requiere_r
@pytest.mark.parametrize("var", ["a", "b", "cc"])
def test_caso_b_predictores_reales_coinciden_con_r(var):
    datos = pd.read_csv(os.path.join(AUDIT, "TX.csv"))
    r = _r("th_%s_R.csv" % var)
    m = thresholds(datos[var].values, 50)

    assert m.shape == r.shape
    assert np.max(np.abs(m - r)) == 0.0


# ==========================================================================
# CASO C -- multivariable: cada variable da la misma cantidad
# ==========================================================================
@requiere_r
def test_caso_c_multivariable_misma_cantidad_por_variable():
    datos = pd.read_csv(os.path.join(AUDIT, "TX.csv"))
    nvars = datos.shape[1]
    for col in datos.columns:
        assert thresholds(datos[col].values, 50).shape[1] == 49
    assert nvars * n_columnas_thresholds(50) == 147


# ==========================================================================
# CASO D -- clases completas: conteo de columnas
# ==========================================================================
#: Columnas que produce ``maxnet.formula`` con ``maxnet.default.regularization``
#: sobre 3 variables continuas y nknots = 50.
COLS_R = {"l": 3, "q": 3, "h": 294, "t": 147, "p": 3, "lq": 6,
          "lqh": 300, "lqt": 153, "lqhp": 303, "lqhpt": 450}


@requiere_r
@pytest.mark.parametrize("clase", sorted(COLS_R))
def test_caso_d_clases_cuentan_coinciden_con_r(clase):
    """``column_count_R == column_count_Py`` para cada clase.

    R usa clases en minuscula (``maxnet.formula``); PyENMeval en mayuscula.
    Se traducen para poder invocar ``build_features``.
    """
    from pyenmeval._maxnet_reg import _etiquetar_columnas
    from pyenmeval.maxnet_model import build_features, compute_hinge_knots

    datos = pd.read_csv(os.path.join(AUDIT, "TX.csv")).values
    nvars = datos.shape[1]
    py = clase.upper()

    if "T" in py:
        # Para la clase T se comprueba la REGLA de columnas, no la matriz
        # completa: ``build_features`` usa nknots columnas por variable y
        # MaxNet usa nknots - 1. Se suman ambas partes y se compara con R.
        con_t = nvars * n_columnas_thresholds(50)
        resto = py.replace("T", "")
        if resto:
            hk = compute_hinge_knots(datos, 50) if "H" in resto else None
            sin_t = build_features(datos, resto, hinge_knots=hk, clamp=False,
                                   nknots=50).shape[1]
        else:
            sin_t = 0
        assert con_t + sin_t == COLS_R[clase]
    else:
        hk = compute_hinge_knots(datos, 50) if "H" in py else None
        mm = build_features(datos, py, hinge_knots=hk, clamp=False, nknots=50)
        assert mm.shape[1] == COLS_R[clase]
        assert len(_etiquetar_columnas(mm, py, 50, nvars)) == mm.shape[1]


# ==========================================================================
# thresholdval
# ==========================================================================
def test_thresholdval_coincide_con_la_comparacion():
    x = np.array([0.0, 0.5, 1.0])
    assert np.array_equal(thresholdval(x, 0.5), [0.0, 1.0, 1.0])
    assert np.array_equal(thresholdval(x, 1.0), [0.0, 0.0, 1.0])


def test_thresholds_rechaza_nknots_invalido():
    with pytest.raises(ValueError, match="nknots"):
        thresholds(np.array([1.0, 2.0]), nknots=1)


def test_thresholds_rechaza_x_vacio():
    with pytest.raises(ValueError, match="no puede estar vac"):
        thresholds(np.array([]), nknots=50)
