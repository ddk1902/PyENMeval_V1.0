"""
Tests focalizados para P1-1: ``metrics.omission_rate``.

Contexto del defecto corregido
------------------------------
La implementacion original dividia el numero de presencias omitidas entre el
numero TOTAL de observaciones::

    y_pred_bin = (y_pred >= threshold).astype(int)
    if np.sum(y_true == 1) == 0:
        return np.nan
    return np.mean((y_true == 1) & (y_pred_bin == 0))

Como ``np.mean`` promedia sobre el vector completo, el denominador incluia los
puntos de background. La consecuencia no era solo un factor de escala: al
aumentar el numero de puntos de background la metrica **disminulia**, de modo
que el valor absoluto dependia del muestreo del background.

La tasa de omision debe dividirse entre el numero de presencias:

    omission_rate = presencias omitidas / numero total de presencias
"""

import numpy as np
import pytest

from pyenmeval.metrics import omission_rate


# --------------------------------------------------------------------------
# CASO 1 -- Caso de auditoria
# --------------------------------------------------------------------------

def test_caso1_auditoria_un_presencia_omitida_sobre_cuatro():
    """4 presencias, 1 omitida -> 1/4 = 0.25.

    Antes devolvia 1/8 = 0.125 por dividir entre el total de observaciones.
    """
    y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    y_pred = np.array([0.9, 0.8, 0.1, 0.9, 0.2, 0.1, 0.8, 0.2])

    result = omission_rate(y_true, y_pred, threshold=0.5)

    assert result == pytest.approx(0.25)


def test_caso1_conteo_explicito():
    """El numerador son las presencias por debajo del umbral."""
    y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    y_pred = np.array([0.9, 0.8, 0.1, 0.9, 0.2, 0.1, 0.8, 0.2])
    y_pred_bin = (y_pred >= 0.5).astype(int)

    n_presences = np.sum(y_true == 1)
    n_omitted = np.sum((y_true == 1) & (y_pred_bin == 0))

    assert n_presences == 4
    assert n_omitted == 1
    assert omission_rate(y_true, y_pred, 0.5) == pytest.approx(n_omitted / n_presences)


# --------------------------------------------------------------------------
# CASO 2 -- Ninguna omision
# --------------------------------------------------------------------------

def test_caso2_sin_omision_devuelve_cero():
    """Todas las presencias por encima del umbral -> 0.0."""
    y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    y_pred = np.array([0.9, 0.8, 0.7, 0.9, 0.2, 0.1, 0.8, 0.2])

    assert omission_rate(y_true, y_pred, threshold=0.5) == pytest.approx(0.0)


def test_caso2_sin_background_todo_detectado():
    """Sin background y todas las presencias detectadas -> 0.0."""
    y_true = np.array([1, 1, 1])
    y_pred = np.array([0.6, 0.7, 0.8])

    assert omission_rate(y_true, y_pred, threshold=0.5) == pytest.approx(0.0)


# --------------------------------------------------------------------------
# CASO 3 -- Todas las presencias omitidas
# --------------------------------------------------------------------------

def test_caso3_todas_omitidas_devuelve_uno():
    """Todas las presencias por debajo del umbral -> 1.0."""
    y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    y_pred = np.array([0.1, 0.2, 0.3, 0.4, 0.9, 0.9, 0.9, 0.9])

    assert omission_rate(y_true, y_pred, threshold=0.5) == pytest.approx(1.0)


def test_caso3_todas_omitidas_sin_background():
    """Sin background y todas omitidas -> 1.0."""
    y_true = np.array([1, 1, 1])
    y_pred = np.array([0.0, 0.1, 0.2])

    assert omission_rate(y_true, y_pred, threshold=0.5) == pytest.approx(1.0)


# --------------------------------------------------------------------------
# CASO 4 -- Sin presencias
# --------------------------------------------------------------------------

def test_caso4_sin_presencias_devuelve_nan():
    """Solo background -> np.nan, nunca ZeroDivisionError."""
    y_true = np.array([0, 0, 0, 0])
    y_pred = np.array([0.1, 0.2, 0.3, 0.4])

    result = omission_rate(y_true, y_pred, threshold=0.5)

    assert np.isnan(result)


def test_caso4_sin_presencias_no_lanza_excepcion():
    """El caso degenerado debe devolver nan, no propagar error."""
    y_true = np.array([0, 0])
    y_pred = np.array([0.9, 0.1])

    try:
        result = omission_rate(y_true, y_pred, 0.5)
    except ZeroDivisionError as exc:  # pragma: no cover
        pytest.fail(f"No debe lanzar ZeroDivisionError: {exc}")

    assert np.isnan(result)


def test_caso4_vector_vacio_devuelve_nan():
    """Un vector sin observaciones no debe producir error."""
    assert np.isnan(omission_rate(np.array([]), np.array([]), 0.5))


def test_caso4_umbral_que_selecciona_todo_como_presencia():
    """Si el umbral hace que toda presencia pase, la omision es 0.0."""
    y_true = np.array([1, 1, 0, 0])
    y_pred = np.array([0.0, 0.0, 0.0, 0.0])

    assert omission_rate(y_true, y_pred, threshold=0.0) == pytest.approx(0.0)


# --------------------------------------------------------------------------
# CASO 5 -- El background no debe afectar el denominador
# --------------------------------------------------------------------------

@pytest.mark.parametrize("n_background", [1, 4, 40, 400, 5000])
def test_caso5_background_no_afecta_el_denominador(n_background):
    """Mismas presencias + distinto background -> misma tasa de omision.

    Este es el test que demuestra directamente que el denominador es el numero
    de presencias y no el numero total de observaciones.
    """
    presencias_true = np.array([1, 1, 1, 1])
    presencias_pred = np.array([0.9, 0.8, 0.1, 0.9])  # 1 presencia omitida

    y_true = np.concatenate([presencias_true, np.zeros(n_background)])
    y_pred = np.concatenate([presencias_pred, np.full(n_background, 0.5)])

    assert omission_rate(y_true, y_pred, 0.5) == pytest.approx(0.25)


def test_caso5_invariante_entre_dos_datasets_con_distinto_background():
    """Comparacion directa entre un dataset con poco y otro con mucho fondo."""
    presencias_true = np.array([1, 1, 1, 1])
    presencias_pred = np.array([0.9, 0.8, 0.1, 0.9])

    y_poco = np.concatenate([presencias_true, np.zeros(2)])
    p_poco = np.concatenate([presencias_pred, np.array([0.3, 0.7])])

    y_mucho = np.concatenate([presencias_true, np.zeros(2000)])
    p_mucho = np.concatenate([presencias_pred, np.full(2000, 0.5)])

    assert omission_rate(y_poco, p_poco, 0.5) == omission_rate(y_mucho, p_mucho, 0.5)


def test_caso5_background_no_altera_la_omision_aunque_todo_falle():
    """Aunque todo el background se clasifique mal, la omision no cambia."""
    presencias_true = np.array([1, 1, 1, 1])
    presencias_pred = np.array([0.9, 0.8, 0.1, 0.9])

    y_true = np.concatenate([presencias_true, np.zeros(50)])
    y_pred = np.concatenate([presencias_pred, np.zeros(50)])  # fondo = 0.0

    assert omission_rate(y_true, y_pred, 0.5) == pytest.approx(0.25)


def test_caso5_escala_lineal_en_numero_de_presencias():
    """Duplicar las presencias y las omitidas mantiene la misma tasa."""
    y_true = np.array([1, 1, 1, 1, 1, 1, 1, 1])
    y_pred = np.array([0.9, 0.8, 0.1, 0.9, 0.9, 0.8, 0.1, 0.9])

    assert omission_rate(y_true, y_pred, 0.5) == pytest.approx(2 / 8)

# --------------------------------------------------------------------------
# Contrato de la API y casos limite
# --------------------------------------------------------------------------

def test_umbral_por_defecto_es_cinco_decimas():
    """La firma debe conservar threshold=0.5 como valor por defecto."""
    y_true = np.array([1, 1, 0, 0])
    y_pred = np.array([0.4, 0.6, 0.1, 0.9])

    con_default = omission_rate(y_true, y_pred)
    con_explicito = omission_rate(y_true, y_pred, 0.5)

    assert con_default == con_explicito
    assert con_default == pytest.approx(0.5)


def test_umbral_afecta_el_resultado():
    """Un umbral distinto reclasifica presencias y cambia la tasa.

    La binarizacion usa ``y_pred >= threshold``, por lo que un valor
    exactamente igual al umbral se considera presencia.
    """
    y_true = np.array([1, 1, 1])
    y_pred = np.array([0.3, 0.5, 0.7])

    # Con 0.5 -> 0.3 queda fuera -> 1 omitida de 3.
    assert omission_rate(y_true, y_pred, 0.5) == pytest.approx(1 / 3)
    # Con 0.4 -> sigue quedando 0.3 fuera -> 1 omitida de 3.
    assert omission_rate(y_true, y_pred, 0.4) == pytest.approx(1 / 3)
    # Con 0.2 -> ninguna fuera -> 0 omitidas.
    assert omission_rate(y_true, y_pred, 0.2) == pytest.approx(0.0)
    # Con 0.7 -> solo 0.7 (y 0.5) quedan fuera -> 2 omitidas de 3.
    assert omission_rate(y_true, y_pred, 0.7) == pytest.approx(2 / 3)


def test_acepta_listas_de_python():
    """La funcion debe operar con listas, no solo con arrays numpy."""
    assert omission_rate([1, 1, 0, 0], [0.9, 0.1, 0.5, 0.5], 0.5) == pytest.approx(0.5)


def test_acepta_etiquetas_booleanas():
    """Un y_true booleano debe comportarse igual que con 1/0 enteros."""
    resultado_bool = omission_rate(np.array([True, True, False]),
                                   np.array([0.9, 0.1, 0.5]), 0.5)
    resultado_ent = omission_rate(np.array([1, 1, 0]),
                                  np.array([0.9, 0.1, 0.5]), 0.5)

    assert resultado_bool == pytest.approx(resultado_ent)


def test_una_sola_presencia_omitida():
    """Con una unica presencia el resultado debe ser 0.0 o 1.0, nunca otro."""
    assert omission_rate(np.array([1]), np.array([0.1]), 0.5) == pytest.approx(1.0)
    assert omission_rate(np.array([1]), np.array([0.9]), 0.5) == pytest.approx(0.0)


def test_resultado_siempre_en_rango_unitario():
    """La tasa debe permanecer dentro de [0, 1] en cualquier escenario."""
    rng = np.random.default_rng(2024)
    for _ in range(50):
        n = int(rng.integers(2, 60))
        y_true = rng.integers(0, 2, size=n)
        if np.sum(y_true == 1) == 0:
            continue
        y_pred = rng.random(n)
        valor = omission_rate(y_true, y_pred, 0.5)
        assert 0.0 <= valor <= 1.0


def test_no_hay_presiones_ni_errores_inesperados():
    """Una matriz de confusion coherente: TSS = 1 - omission."""
    y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    y_pred = np.array([0.9, 0.8, 0.1, 0.9, 0.2, 0.1, 0.8, 0.2])

    from pyenmeval.metrics import tss

    # 4 presencias, 3 detectadas -> omission 0.25, sensibilidad 0.75.
    assert omission_rate(y_true, y_pred, 0.5) == pytest.approx(0.25)
    assert tss(y_true, y_pred, 0.5) == pytest.approx(0.5)


# --------------------------------------------------------------------------
# Regresion: las demas metricas no deben cambiar
# --------------------------------------------------------------------------

def test_regresion_otras_metricas_conservan_su_valor():
    """AUC, TSS, accuracy, kappa y PPS no fueron modificadas.

    Valores de referencia calculados sobre el baseline d56cd9b.
    """
    from pyenmeval.metrics import (
        accuracy,
        auc,
        kappa,
        predicted_presence_sum,
        tss,
    )

    y_true = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    y_pred = np.array([0.9, 0.8, 0.1, 0.9, 0.2, 0.1, 0.8, 0.2])

    assert auc(y_true, y_pred) == pytest.approx(0.75)
    assert tss(y_true, y_pred, 0.5) == pytest.approx(0.5)
    assert accuracy(y_true, y_pred, 0.5) == pytest.approx(0.75)
    assert kappa(y_true, y_pred, 0.5) == pytest.approx(0.5)
    assert predicted_presence_sum(y_pred, 0.5) == pytest.approx(4)


def test_regresion_auc_una_sola_clase_sigue_dando_nan():
    """La guarda de auc no fue tocada."""
    from pyenmeval.metrics import auc

    assert np.isnan(auc(np.array([1, 1, 1]), np.array([0.2, 0.3, 0.4])))
    assert np.isnan(auc(np.array([0, 0, 0]), np.array([0.2, 0.3, 0.4])))


def test_regresion_tss_kappa_en_caso_degradado():
    """Los casos borde de tss y kappa mantienen su comportamiento."""
    from pyenmeval.metrics import kappa, tss

    y_true = np.array([1, 1, 1, 1])
    y_pred = np.array([0.9, 0.9, 0.9, 0.9])

    assert np.isnan(tss(y_true, y_pred, 0.5))
    assert np.isnan(kappa(y_true, y_pred, 0.5))


# --------------------------------------------------------------------------
# Integracion con el pipeline
# --------------------------------------------------------------------------

def test_integracion_omission_rate_se_puede_importar_desde_el_paquete():
    """El simbolo debe seguir exportado desde el submodulo del paquete."""
    from pyenmeval.metrics import omission_rate as imported

    assert callable(imported)


def test_integracion_enmevaluate_importa_omission_rate():
    """``enmevaluate`` debe seguir importando la funcion sin cambios."""
    from pyenmeval import enmevaluate

    assert callable(enmevaluate.omission_rate)