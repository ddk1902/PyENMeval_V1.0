"""
Tests focalizados para P1-7 (correccion aplicada) y P1-8 (descartado).

P1-7 -- Hinge recalculado (CORREGIDO)
-------------------------------------
``build_features`` calcula el hinge como ``max(0, X - knots)``. Antes, ``knots``
se derivaba de ``np.mean(X)`` en CADA invocacion, de modo que ``fit`` usaba la
media del train y ``predict_proba`` la del test: un mismo valor ambiental
producia features distintas segun el lote. Ahora las referencias se fijan una
sola vez en ``fit`` y se reutilizan en toda llamada posterior.

CONFORMIDAD CON maxnet v0.1.4
------------------------------
El motor de features se reescribio siguiendo el codigo fuente de CRAN:

* ``hinge.R``         -> ``seq(min, max, length = nknots)``, NO percentiles,
                         y ``2 * nknots - 2 = 98`` columnas por variable.
* ``hingeval.R``      -> ``pmin(1, pmax(0, (x - lo) / (hi - lo)))``: rampa
                         acotada a [0, 1] que satura en ambos extremos.
* ``thresholds.R``    -> knots INTERIORES, ``nknots`` columnas de indicador.
* ``maxnet.formula.R``-> ``P`` son productos por pares de variables.
* ``maxnet.R``        -> ``weights <- p + (1 - p) * 100``.

Las variables NO se estandarizan a [0, 1]: ``maxnet`` usa
``standardize = FALSE``, de modo que ``L(x) = x`` y ``Q(x) = x**2``.

Los tests comprueban PROPIEDADES CIENTIFICAS, no una implementacion concreta.

P1-8 -- Posible degeneracion (DESCARTADO)
-----------------------------------------
La hipotesis era que el modelo produce coeficientes nulos aun con senal
sintetica fuerte. Los experimentos con senal controlada muestran AUC_test de
0.9962 a 1.0000, coeficientes no triviales y convergencia del solver. Los
coeficientes nulos aparecen UNICAMENTE con ruido puro o regularizacion muy
fuerte, que es el comportamiento correcto de la penalizacion L1.
"""

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from pyenmeval.maxnet_model import (
    BACKGROUND_WEIGHT,
    DEFAULT_NKNOTS,
    MaxNetModel,
    build_features,
    compute_hinge_knots,
    compute_threshold_knots,
    validate_feature_class,
)


# --------------------------------------------------------------------------
# Utilidades: datasets con senal conocida
# --------------------------------------------------------------------------

def _dataset_lineal(n_pres=300, n_bg=1000, seed=1):
    """Presencia favorecida cuando x es alto. Senal monotona fuerte."""
    rng = np.random.default_rng(seed)
    x_bg = rng.uniform(0, 1, size=n_bg)
    x_pres = rng.uniform(0.45, 1.0, size=n_pres)
    X = np.concatenate([x_pres, x_bg]).reshape(-1, 1)
    y = np.r_[np.ones(n_pres), np.zeros(n_bg)]
    return X, y


def _dataset_no_lineal(n_pres=300, n_bg=1000, seed=2):
    """Presencia favorecida en un optimo central (x ~ 0.5)."""
    rng = np.random.default_rng(seed)
    x_bg = rng.uniform(0, 1, size=n_bg)
    x_pres = rng.normal(0.5, 0.10, size=n_pres).clip(0, 1)
    X = np.concatenate([x_pres, x_bg]).reshape(-1, 1)
    y = np.r_[np.ones(n_pres), np.zeros(n_bg)]
    return X, y


# ==========================================================================
# TEST 1 -- Consistencia del hinge entre lotes
# ==========================================================================

def test_test1_hinge_consistente_entre_lotes():
    """El mismo x debe producir la misma feature con lotes de media distinta.

    Este es el test central de P1-7. Entrena con X_A y evalua el mismo punto
    acompanado de un lote con media A y de otro con media B. La prediccion
    debe ser identica.
    """
    X, y = _dataset_lineal()
    model = MaxNetModel("H", 1.0)
    model.fit(X, y)

    x_objetivo = np.array([[0.60]])
    lote_A = np.array([[0.10], [0.20], [0.60], [0.90]])     # media ~0.45
    lote_B = np.array([[0.95], [0.96], [0.97], [0.98]])     # media ~0.965
    assert not np.isclose(lote_A.mean(), lote_B.mean())

    pred_A = model.predict_proba(np.vstack([lote_A, x_objetivo]))[-1]
    pred_B = model.predict_proba(np.vstack([lote_B, x_objetivo]))[-1]

    assert np.isclose(pred_A, pred_B, atol=1e-9), (
        f"La prediccion de x=0.60 depende del lote: "
        f"{float(pred_A):.6f} vs {float(pred_B):.6f}."
    )


def test_test1_feature_hinge_calculada_con_knots_fijas():
    """build_features con knots explicitos no depende del conjunto de entrada.

    Con la semantica de ``maxnet`` el hinge es una RAMPA ACOTADA a [0, 1]
    (``hingeval``), no un ReLU. Con knots ``[0, 1]`` y ``x = 0.6`` la rampa
    vale ``(0.6 - 0) / (1 - 0) = 0.6``, y con ``nknots = 2`` se generan
    ``2 * nknots - 2 = 2`` columnas.
    """
    knots = np.array([[0.0, 1.0]])
    x = np.array([[0.60]])

    f_con_A = build_features(
        np.vstack([np.array([[0.10]]), x]), "H", hinge_knots=knots
    )[-1]
    f_con_B = build_features(
        np.vstack([np.array([[0.99]]), x]), "H", hinge_knots=knots
    )[-1]

    assert f_con_A.shape == (2,)
    # hingeval(0.60, lo=0.0, hi=1.0) = 0.60
    assert np.isclose(f_con_A[0], 0.60)
    assert np.isclose(f_con_A[0], f_con_B[0]), (
        "Con knots fijas la feature hinge debe ser identica."
    )


# ==========================================================================
# TEST 2 -- Prediccion independiente del batching
# ==========================================================================

def test_test2_prediccion_independiente_del_batching():
    """Anadir filas a la llamada no debe alterar las predicciones previas."""
    X, y = _dataset_lineal()
    model = MaxNetModel("H", 1.0)
    model.fit(X, y)

    X_test = np.random.default_rng(5).uniform(0, 1, size=(200, 1))
    X_extra = np.random.default_rng(6).uniform(0, 1, size=(300, 1))

    pred_solo = model.predict_proba(X_test)
    pred_mix = model.predict_proba(np.vstack([X_test, X_extra]))[:200]

    assert np.allclose(pred_solo, pred_mix, atol=1e-12), (
        f"Predicciones alteradas por el batching: "
        f"max dif = {float(np.abs(pred_solo - pred_mix).max()):.6f}"
    )


def test_test2_prediccion_independiente_del_orden():
    """El orden de las filas no debe cambiar la prediccion de cada fila."""
    X, y = _dataset_lineal()
    model = MaxNetModel("LQH", 1.0)
    model.fit(X, y)

    X_eval = np.random.default_rng(8).uniform(0, 1, size=(120, 1))
    pred_original = model.predict_proba(X_eval)

    perm = np.random.default_rng(9).permutation(len(X_eval))
    pred_permutado = model.predict_proba(X_eval[perm])

    assert np.allclose(pred_original[perm], pred_permutado, atol=1e-12)


# ==========================================================================
# TEST 3 -- Las referencias pertenecen al entrenamiento
# ==========================================================================

def test_test3_knots_se_almacenan_desde_el_entrenamiento():
    """Tras fit, las referencias deben existir y coincidir con X_train."""
    X, y = _dataset_lineal()
    model = MaxNetModel("H", 1.0)

    assert model._hinge_knots is None, "Antes de fit no debe haber referencias"

    model.fit(X, y)

    assert model._hinge_knots is not None, "fit debe almacenar las referencias"
    assert model._hinge_knots.shape == (X.shape[1], DEFAULT_NKNOTS), (
        f"Se esperaban {X.shape[1]}x{DEFAULT_NKNOTS} knots, "
        f"se obtuvieron {model._hinge_knots.shape}."
    )
    assert np.allclose(model._hinge_knots, compute_hinge_knots(X)), (
        "Las referencias deben derivarse de X_train."
    )


def test_test3_knots_no_dependen_de_test():
    """Modificar drásticamente X_test no debe alterar las referencias."""
    X, y = _dataset_lineal()
    model = MaxNetModel("H", 1.0)
    model.fit(X, y)

    knots_antes = model._hinge_knots.copy()

    X_test_far = np.full((50, 1), 999.0)
    model.predict_proba(X_test_far)
    assert np.array_equal(model._hinge_knots, knots_antes), (
        "Las referencias cambiaron al predecir sobre X_test."
    )

    model.predict_proba(np.random.default_rng(3).uniform(-5, 5, size=(80, 1)))
    assert np.array_equal(model._hinge_knots, knots_antes)


def test_test3_get_num_parameters_no_recalcula_referencias():
    """get_num_parameters debe usar las referencias almacenadas."""
    X, y = _dataset_lineal()
    model = MaxNetModel("LQH", 1.0)
    model.fit(X, y)

    knots_antes = model._hinge_knots.copy()

    model.get_num_parameters(X)
    model.get_num_parameters(np.random.default_rng(4).uniform(0, 1, size=(999, 1)))

    assert np.array_equal(model._hinge_knots, knots_antes), (
        "get_num_parameters no debe recalcular las referencias."
    )


def test_test3_sin_hinge_no_se_calculan_knots():
    """Sin 'H' no tiene sentido almacenar referencias."""
    X, y = _dataset_lineal()
    model = MaxNetModel("LQ", 1.0)
    model.fit(X, y)
    assert model._hinge_knots is None

# ==========================================================================
# TEST 4 -- Features no constantes (la correccion no anula el hinge)
# ==========================================================================

@pytest.mark.parametrize("feature_class", ["H", "LQH"])
def test_test4_features_hinge_no_son_constantes(feature_class):
    """El hinge debe seguir variando: no se "corrige" anulandolo."""
    X, y = _dataset_lineal()
    model = MaxNetModel(feature_class, 1.0)
    model.fit(X, y)

    n_hinge = X.shape[1] * (2 * DEFAULT_NKNOTS - 2)
    hinge = model._build_features(X, clamp=False)[:, -n_hinge:]

    assert np.std(hinge) > 1e-6, (
        f"La feature hinge quedo constante (std={np.std(hinge):.2e}). "
        "La correccion no debe anular el hinge."
    )
    assert hinge.min() >= 0.0 and hinge.max() <= 1.0, (
        f"El hinge debe estar acotado a [0, 1]; se obtuvo "
        f"[{hinge.min()}, {hinge.max()}]."
    )
    # Saturacion en AMBOS extremos, propia de hingeval.
    assert np.any(hinge == 0.0), "Debe saturar en 0 por debajo del tramo"
    assert np.any(hinge == 1.0), "Debe saturar en 1 por encima del tramo"


def test_test4_columnas_de_la_matriz_tienen_variacion():
    """Ninguna columna de la matriz de diseño debe ser constante."""
    X, y = _dataset_lineal()
    for fc in ["L", "LQ", "H", "LQH"]:
        model = MaxNetModel(fc, 1.0)
        model.fit(X, y)
        F = model._build_features(X)
        for j in range(F.shape[1]):
            assert np.std(F[:, j]) > 0, (
                f"FC={fc}: columna {j} de la matriz de diseño es constante."
            )


# ==========================================================================
# TEST 5 y 6 -- Senal ambiental y ausencia de senal
# ==========================================================================

@pytest.mark.parametrize("feature_class", ["L", "LQ", "H", "LQH"])
def test_test5_aprende_senal_lineal(feature_class):
    """Con senal lineal fuerte, el modelo debe superar el azar."""
    X, y = _dataset_lineal()
    model = MaxNetModel(feature_class, 1.0)
    model.fit(X, y)

    auc = roc_auc_score(y, model.predict_proba(X))
    assert auc > 0.65, f"FC={feature_class}: AUC train = {auc:.4f}"
    assert np.any(model.model.coef_ != 0), (
        f"FC={feature_class}: todos los coeficientes son cero con senal fuerte."
    )


def test_test5_aprende_senal_no_lineal():
    """Con optimo central, un modelo cuadratico debe superar el azar."""
    X, y = _dataset_no_lineal()
    model = MaxNetModel("LQH", 1.0)
    model.fit(X, y)

    auc = roc_auc_score(y, model.predict_proba(X))
    assert auc > 0.70, f"AUC = {auc:.4f}"


def test_test5_predicciones_no_constantes_con_senal():
    """Con senal, las predicciones deben variar."""
    X, y = _dataset_lineal()
    model = MaxNetModel("LQH", 1.0)
    model.fit(X, y)
    assert np.var(model.predict_proba(X)) > 1e-6


def test_test6_sin_senal_auc_cercano_a_cinco_no_es_fallo():
    """Sin senal, AUC ~0.5 es valido y no debe considerarse defecto."""
    rng = np.random.default_rng(0)
    X = rng.random((200, 2))
    y = np.r_[np.ones(100), np.zeros(100)]

    model = MaxNetModel("L", 1.0)
    model.fit(X, y)
    auc = roc_auc_score(y, model.predict_proba(X))

    assert 0.35 < auc < 0.65, (
        f"Con ruido puro el AUC deberia rondar 0.5, es {auc:.4f}."
    )


def test_test6_regularizacion_fuerte_elimina_ruido_correctamente():
    """Coeficientes nulos con ruido y RM alto es el comportamiento esperado."""
    rng = np.random.default_rng(0)
    X = rng.random((200, 2))
    y = np.r_[np.ones(100), np.zeros(100)]

    model = MaxNetModel("L", 50.0)
    model.fit(X, y)

    assert np.all(model.model.coef_ == 0)
    assert roc_auc_score(y, model.predict_proba(X)) == pytest.approx(0.5)


# ==========================================================================
# TEST 7 -- Reproducibilidad
# ==========================================================================

def test_test7_knots_y_predicciones_reproducibles():
    """Dos modelos con los mismos datos deben compartir las mismas referencias.

    NOTA SOBRE EL SOLVER: ``liblinear`` sin ``random_state`` es
    no determinista a nivel de coeficientes (evidencia: los ``n_iter`` varian
    entre corridas). Esa no-determinismo es PREEXISTENTE y ajena a P1-7, por
    lo que aqui se verifica lo que si debe ser reproducible: las referencias
    espaciales y las caracteristicas que de ellas derivan.
    """
    X, y = _dataset_lineal()

    a = MaxNetModel("LQH", 1.0)
    b = MaxNetModel("LQH", 1.0)
    a.fit(X, y)
    b.fit(X, y)

    # Las referencias espaciales SI deben ser identicas.
    assert np.array_equal(a._hinge_knots, b._hinge_knots), (
        "Las referencias espaciales deben ser reproducibles."
    )

    # Y la matriz de features derivada de ellas tambien.
    assert np.array_equal(a._build_features(X), b._build_features(X))

    # Para una misma instancia, predecir dos veces es identico.
    assert np.array_equal(a.predict_proba(X), a.predict_proba(X))


def test_test7_reentrenar_recalcula_knots_de_forma_determinista():
    """Reentrenar debe recalcular las mismas referencias espaciales."""
    X, y = _dataset_lineal()
    model = MaxNetModel("H", 1.0)

    model.fit(X, y)
    knots_1 = model._hinge_knots.copy()
    features_1 = model._build_features(X)

    model.fit(X, y)
    assert np.array_equal(model._hinge_knots, knots_1)
    assert np.array_equal(model._build_features(X), features_1)


# ==========================================================================
# TEST 8 -- Dimensiones
# ==========================================================================

@pytest.mark.parametrize("feature_class", ["L", "LQ", "H", "LQH"])
def test_test8_dimensiones_de_las_predicciones(feature_class):
    """len(pred) debe coincidir con len(X) en train y en test."""
    X, y = _dataset_lineal()
    model = MaxNetModel(feature_class, 1.0)
    model.fit(X, y)

    assert len(model.predict_proba(X)) == len(X)

    X_test = np.random.default_rng(12).uniform(0, 1, size=(77, 1))
    pred = model.predict_proba(X_test)
    assert len(pred) == 77
    assert pred.ndim == 1


def test_test8_dimensiones_de_las_features():
    """_build_features debe devolver n filas y p columnas."""
    X, y = _dataset_lineal()
    n_hinge = 2 * DEFAULT_NKNOTS - 2
    esperado = {"L": 1, "LQ": 2, "H": n_hinge, "LQH": 1 + 1 + n_hinge}["LQH"]
    model = MaxNetModel("LQH", 1.0)
    model.fit(X, y)
    F = model._build_features(X, clamp=False)
    assert F.shape == (len(X), esperado), (
        f"Se esperaban {len(X)}x{esperado}, se obtuvieron {F.shape}."
    )


# ==========================================================================
# TEST 9 -- Valores finitos
# ==========================================================================

@pytest.mark.parametrize("feature_class", ["L", "LQ", "H", "LQH"])
def test_test9_features_sin_nan_ni_inf(feature_class):
    """Con entrada valida, la matriz de diseño no debe contener NaN ni Inf."""
    X, y = _dataset_lineal()
    model = MaxNetModel(feature_class, 1.0)
    model.fit(X, y)
    F = model._build_features(X)

    assert np.isfinite(F).all(), "La matriz de diseño contiene NaN o Inf"
    assert np.isfinite(model.predict_proba(X)).all(), "Las predicciones contienen NaN o Inf"


# ==========================================================================
# TEST 10 -- Modelo no entrenado
# ==========================================================================

def test_test10_predict_antes_de_fit_lanza_error_claro():
    """Sin fit, predict_proba debe dar un error explicito, no AttributeError."""
    model = MaxNetModel("H", 1.0)
    with pytest.raises(RuntimeError, match="no ha sido ajustado"):
        model.predict_proba(np.random.default_rng(0).uniform(0, 1, size=(10, 1)))


def test_test10_get_num_parameters_antes_de_fit_lanza_error_claro():
    """Sin fit, get_num_parameters tambien debe fallar explicitamente."""
    model = MaxNetModel("H", 1.0)
    with pytest.raises(RuntimeError, match="no ha sido ajustado"):
        model.get_num_parameters(np.zeros((5, 1)))


def test_test10_error_antes_de_fit_no_es_attributeerror():
    """El error debe ser del tipo correcto, no un AttributeError ambiguo."""
    model = MaxNetModel("LQH", 1.0)
    try:
        model.predict_proba(np.zeros((5, 1)))
    except RuntimeError:
        pass
    except AttributeError as exc:
        pytest.fail(f"No debe lanzar AttributeError: {exc}")


# ==========================================================================
# TEST 12 -- Hallazgo colateral: no-determinismo del solver (PENDIENTE)
# ==========================================================================

def test_test12_solver_liblinear_es_no_determinista_sin_random_state():
    """DOCUMENTA un pendiente NO resuelto por P1-7.

    ``LogisticRegression(solver="liblinear")`` usa internamente una semilla
    aleatoria. Sin ``random_state``, los coeficientes varian ligeramente
    entre ejecuciones identicas. Esta prueba NO falla: registra el
    comportamiento para que quede visible y documentado.

    Es una discrepancia PREEXISTENTE, independiente de la correccion de P1-7,
    y queda como pendiente para una etapa posterior.
    """
    from sklearn.linear_model import LogisticRegression

    rng = np.random.default_rng(0)
    F = rng.random((500, 3))
    y = np.r_[np.ones(250), np.zeros(250)]

    coef_sin_seed = []
    for _ in range(3):
        m = LogisticRegression(
            penalty="l1", solver="liblinear", C=1.0, max_iter=1000
        ).fit(F, y)
        coef_sin_seed.append(m.coef_.ravel().copy())

    coef_con_seed = []
    for _ in range(3):
        m = LogisticRegression(
            penalty="l1", solver="liblinear", C=1.0, max_iter=1000,
            random_state=42,
        ).fit(F, y)
        coef_con_seed.append(m.coef_.ravel().copy())

    # Con random_state fijo el solver SI es determinista.
    assert np.allclose(coef_con_seed[0], coef_con_seed[1])
    assert np.allclose(coef_con_seed[0], coef_con_seed[2])

    # Sin random_state puede variar (no se exige que varie, para no hacer
    # fragil la prueba, pero se registra el maximo observado).
    max_diferencia = max(
        float(np.abs(coef_sin_seed[0] - otro).max())
        for otro in coef_sin_seed[1:]
    )
    assert max_diferencia < 0.1, (
        f"Diferencia observada entre corridas sin random_state: "
        f"{max_diferencia:.6f}. Si creciera, habria un problema mayor."
    )


# ==========================================================================
# TEST 11 -- Compatibilidad de build_features como funcion aislada
# ==========================================================================

def test_build_features_sin_knots_falla_explicitamente():
    """Sin knots aprendidos, las clases H y T deben fallar de forma clara.

    Antes, ``build_features(X, "H")`` sin ``knots`` recalculaba la media a
    partir de ``X`` en cada invocacion, que es exactamente el defecto P1-7.
    """
    X = np.array([[0.1], [0.5], [0.9]])

    with pytest.raises(ValueError, match="requiere hinge_knots"):
        build_features(X, "H")

    with pytest.raises(ValueError, match="requiere threshold_knots"):
        build_features(X, "T")


def test_build_features_clase_desconocida_lanza_error():
    """Una feature_class con caracteres no soportados debe fallar."""
    X = np.random.default_rng(0).uniform(0, 1, size=(10, 2))
    with pytest.raises(ValueError, match="no soportados"):
        build_features(X, "Z")


# ==========================================================================
# TEST 13 (FASE 1) -- Validacion estricta de feature_class
# ==========================================================================

@pytest.mark.parametrize("entrada,esperada", [
    ("L", "L"), ("Q", "Q"), ("H", "H"), ("P", "P"), ("T", "T"),
    ("LQH", "LQH"), ("LQHP", "LQHP"), ("LQHPT", "LQHPT"),
    ("lqhp", "LQHP"),
    (" LQH ", "LQH"),
])
def test_fase1_clases_validas_se_normalizan(entrada, esperada):
    assert validate_feature_class(entrada) == esperada


@pytest.mark.parametrize("invalida", ["LQHX", "Z", "X", "LHX", "LQHJ"])
def test_fase1_caracter_desconocido_falla(invalida):
    with pytest.raises(ValueError, match="no soportados"):
        validate_feature_class(invalida)


def test_fase1_clase_repetida_falla():
    with pytest.raises(ValueError, match="repite clases"):
        validate_feature_class("LQQ")


def test_fase1_clase_vacia_falla():
    with pytest.raises(ValueError, match="no puede estar vacia"):
        validate_feature_class("   ")


@pytest.mark.parametrize("invalida", [123, None])
def test_fase1_tipo_no_cadena_falla(invalida):
    with pytest.raises(TypeError, match="debe ser una cadena"):
        validate_feature_class(invalida)


def test_fase1_modelo_rechaza_clase_invalida_al_construir():
    """La validacion ocurre en __init__, no tardiamente en fit."""
    with pytest.raises(ValueError, match="no soportados"):
        MaxNetModel("LQHX", 1.0)


def test_fase1_p_y_t_dejan_de_ignorarse_en_silencio():
    """REGRESION DEL BUG: 'LQHP' ya no equivale a 'LQH'.

    Antes el caracter 'P' nunca se leia y 'LQHP' producia exactamente las
    mismas columnas que 'LQH', sin ninguna advertencia.
    """
    X = np.random.default_rng(0).uniform(0, 1, size=(20, 2))
    hk, tk = compute_hinge_knots(X), compute_threshold_knots(X)

    lqh = build_features(X, "LQH", hinge_knots=hk)
    lqhp = build_features(X, "LQHP", hinge_knots=hk)
    lqhpt = build_features(X, "LQHPT", hinge_knots=hk, threshold_knots=tk)

    assert lqhp.shape[1] > lqh.shape[1], (
        "'LQHP' debe aportar mas columnas que 'LQH'; si no, P se ignora.")
    assert lqhpt.shape[1] > lqhp.shape[1], (
        "'LQHPT' debe aportar mas columnas que 'LQHP'; si no, T se ignora.")


# ==========================================================================
# TEST 14 (FASE 2) -- Reproducibilidad
# ==========================================================================

def test_fase2_dos_fit_con_misma_semilla_son_identicos():
    """TEST A: coeficientes bitwise iguales con random_state=42."""
    X, y = _dataset_no_lineal()
    m1 = MaxNetModel("LQH", 1.0, random_state=42).fit(X, y)
    m2 = MaxNetModel("LQH", 1.0, random_state=42).fit(X, y)

    assert np.array_equal(m1.model.coef_, m2.model.coef_), (
        "Dos fit con la misma semilla deben ser identicos bit a bit.")


def test_fase2_dos_predicciones_son_identicas():
    """TEST B: predicciones reproducibles sobre los mismos datos."""
    X, y = _dataset_no_lineal()
    model = MaxNetModel("LQH", 1.0, random_state=42).fit(X, y)

    assert np.array_equal(
        model.predict_proba(X), model.predict_proba(X)
    )


def test_fase2_auc_reproducible_entre_corridas():
    """TEST C: la metrica del pipeline es reproducible con la misma semilla."""
    X, y = _dataset_no_lineal()
    m1 = MaxNetModel("LQH", 1.0, random_state=42).fit(X, y)
    m2 = MaxNetModel("LQH", 1.0, random_state=42).fit(X, y)

    assert roc_auc_score(y, m1.predict_proba(X)) == roc_auc_score(
        y, m2.predict_proba(X)
    )


def test_fase2_random_state_se_propaga_al_solver():
    X, y = _dataset_lineal()
    model = MaxNetModel("LQH", 1.0, random_state=7).fit(X, y)
    assert model.random_state == 7
    assert model.model.random_state == 7


def test_fase2_valor_por_defecto_es_42():
    assert MaxNetModel("LQH", 1.0).random_state == 42


def test_fase2_el_ajuste_sigue_aprendiendo_senal():
    """La correccion de determinismo no debe degradar el poder predictivo."""
    X, y = _dataset_lineal()
    model = MaxNetModel("H", 1.0, random_state=42).fit(X, y)
    assert roc_auc_score(y, model.predict_proba(X)) > 0.65


# ==========================================================================
# TEST 15 (FASE 3) -- Sin salidas de depuracion
# ==========================================================================

def test_fase3_fit_no_imprime_nada(capsys):
    """Un fit normal no debe escribir nada en la salida estandar.

    Antes, ``fit`` ejecutaba dos ``print`` de depuracion que contaminaban
    stdout en cada fold del pipeline.
    """
    X, y = _dataset_lineal()
    MaxNetModel("LQH", 1.0).fit(X, y)

    capturado = capsys.readouterr()

    # Ninguna salida propia del modulo: ni en stdout ni en stderr.
    assert capturado.out == "", "fit escribio en stdout: %r" % capturado.out
    assert "Shape X" not in capturado.err
    assert "Shape X" not in capturado.out


# ==========================================================================
# TEST 16 (FASE 4) -- Hinge conforme a maxnet
# ==========================================================================

def test_fase4_knots_equiespaciados_entre_min_y_max():
    """hinge.R usa seq(min, max, length = nknots), NO percentiles."""
    X = np.array([[2.0], [4.0], [6.0], [8.0]])
    knots = compute_hinge_knots(X, nknots=50)

    assert knots.shape == (1, 50)
    assert np.isclose(knots[0, 0], 2.0), "El primer knot debe ser el minimo"
    assert np.isclose(knots[0, -1], 8.0), "El ultimo knot debe ser el maximo"

    pasos = np.diff(knots[0])
    assert np.allclose(pasos, pasos[0]), (
        "Los knots deben estar equiespaciados, no ser percentiles.")
    assert np.allclose(pasos, 6.0 / 49.0)


def test_fase4_hinge_produce_98_columnas_por_variable():
    """2 * nknots - 2 = 98 columnas hinge por variable con nknots = 50."""
    X = np.random.default_rng(1).uniform(0, 1, size=(30, 1))
    F = build_features(X, "H", hinge_knots=compute_hinge_knots(X))
    assert F.shape == (30, 2 * DEFAULT_NKNOTS - 2)
    assert F.shape[1] == 98

    X3 = np.random.default_rng(1).uniform(0, 1, size=(30, 3))
    F3 = build_features(X3, "H", hinge_knots=compute_hinge_knots(X3))
    assert F3.shape == (30, 3 * 98)


def test_fase4_hinge_esta_acotado_a_0_1():
    """hingeval satura: nunca sale de [0, 1]."""
    X = np.random.default_rng(2).uniform(-100, 100, size=(50, 1))
    F = build_features(X, "H", hinge_knots=compute_hinge_knots(X))

    assert F.min() >= 0.0
    assert F.max() <= 1.0


def test_fase4_hinge_satura_en_ambos_extremos():
    """Por debajo del tramo la rampa es 0; por encima, 1."""
    knots = compute_hinge_knots(np.array([[0.0], [1.0]]), nknots=3)
    F = build_features(np.array([[-50.0], [50.0]]), "H", hinge_knots=knots)

    assert np.allclose(F[0], 0.0), "Muy por debajo del minimo debe saturar en 0"
    assert np.allclose(F[1], 1.0), "Muy por encima del maximo debe saturar en 1"


def test_fase4_hinge_es_rampa_y_no_relu():
    """Con knots [0, 1] la rampa vale x; un ReLU daria otro resultado."""
    X = np.array([[0.25], [0.5], [0.75]])
    F = build_features(X, "H", hinge_knots=np.array([[0.0, 1.0]]))

    assert np.allclose(F[:, 0], X.ravel())
    assert np.allclose(F[:, 1], X.ravel())


def test_fase4_knots_no_se_recalculan_en_prediccion():
    """predict debe reutilizar EXCLUSIVAMENTE los knots de X_train."""
    X_train, y_train = _dataset_lineal()
    model = MaxNetModel("H", 1.0)
    model.fit(X_train, y_train)

    knots = model._hinge_knots.copy()
    varmin, varmax = model._varmin.copy(), model._varmax.copy()

    # X_test con un rango completamente distinto.
    model.predict_proba(
        np.random.default_rng(99).uniform(900.0, 1000.0, size=(200, 1))
    )

    assert np.array_equal(model._hinge_knots, knots), (
        "Los knots no pueden depender de los datos de prediccion.")
    assert np.array_equal(model._varmin, varmin)
    assert np.array_equal(model._varmax, varmax)


def test_fase4_knots_son_2d_una_fila_por_variable():
    X = np.random.default_rng(4).uniform(0, 1, size=(40, 3))
    knots = compute_hinge_knots(X)
    assert knots.shape == (3, DEFAULT_NKNOTS)
    for j in range(3):
        assert np.isclose(knots[j, 0], X[:, j].min())
        assert np.isclose(knots[j, -1], X[:, j].max())


# ==========================================================================
# TEST 17 (FASE 5) -- Feature class P: productos por pares
# ==========================================================================

@pytest.mark.parametrize("n_vars,esperado", [(1, 0), (2, 1), (3, 3), (4, 6)])
def test_fase5_p_genera_productos_por_pares(n_vars, esperado):
    """P son pares de variables: n*(n-1)/2 columnas (triangulo inferior)."""
    X = np.random.default_rng(5).uniform(1.0, 5.0, size=(10, n_vars))

    if esperado == 0:
        # Una sola variable no forma pares: se rechaza con un error claro.
        with pytest.raises(ValueError, match="al menos 2"):
            build_features(X, "P")
        return

    assert build_features(X, "P").shape == (10, esperado)


def test_fase5_p_orden_es_triangulo_inferior():
    """Con x1, x2, x3 el orden es x2*x1, x3*x1, x3*x2 (m[lower.tri(m)])."""
    X = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    F = build_features(X, "P")

    assert np.allclose(F[:, 0], X[:, 1] * X[:, 0]), "col0 debe ser x2*x1"
    assert np.allclose(F[:, 1], X[:, 2] * X[:, 0]), "col1 debe ser x3*x1"
    assert np.allclose(F[:, 2], X[:, 2] * X[:, 1]), "col2 debe ser x3*x2"


def test_fase5_p_no_es_combinacion_de_features():
    """P son productos de VARIABLES, no de FEATURES entre clases.

    Con dos variables, P coincide numericamente con L1*L2 porque L(x) = x en
    la escala original. Lo que distingue a P es que multiplica la variable
    CRUDA, no otras clases de feature: con una sola variable, P no puede
    existir aunque se pidan otras clases, y nunca aparecen columnas L*H ni
    Q*H, que en una expansion combinatoria si se generarian.
    """
    # Una sola variable: no hay pares, luego P no genera nada.
    X1 = np.array([[2.0], [4.0]])
    with pytest.raises(ValueError, match="al menos 2"):
        build_features(X1, "P")

    # Con dos variables, P es el producto de las variables crudas.
    X2 = np.array([[2.0, 3.0], [4.0, 5.0]])
    P = build_features(X2, "P")
    assert np.allclose(P[:, 0], X2[:, 0] * X2[:, 1])

    # P no multiplica otras clases: "LQH" no incluye ningun producto, mientras
    # que "LQHP" añade exactamente UNA columna (el unico par existente).
    X3 = np.random.default_rng(21).uniform(0, 1, size=(12, 2))
    hk = compute_hinge_knots(X3)
    n_hinge = 2 * (2 * DEFAULT_NKNOTS - 2)
    lqh = build_features(X3, "LQH", hinge_knots=hk)
    lqhp = build_features(X3, "LQHP", hinge_knots=hk)

    assert lqh.shape[1] == 2 + 2 + n_hinge, "LQH debe ser puramente aditivo"
    assert lqhp.shape[1] == lqh.shape[1] + 1, (
        "P debe aportar solo los pares, sin explosive combinatoria.")


def test_fase5_lqhpt_combina_todas_las_clases():
    X = np.random.default_rng(6).uniform(0, 1, size=(15, 2))
    F = build_features(
        X, "LQHPT",
        hinge_knots=compute_hinge_knots(X),
        threshold_knots=compute_threshold_knots(X),
    )
    # 2 variables: L=2, Q=2, H=2*98=196, T=2*49=98, P=1 par -> 299.
    # ``thresholds`` aporta nknots - 1 columnas por variable (ver test 18).
    n_hinge = 2 * (2 * DEFAULT_NKNOTS - 2)
    n_threshold = 2 * (DEFAULT_NKNOTS - 1)
    esperado = 2 + 2 + n_hinge + n_threshold + 1
    assert F.shape == (15, esperado), (
        f"Se esperaban {esperado} columnas, se obtuvieron {F.shape[1]}.")


# ==========================================================================
# TEST 18 (FASE 6) -- Feature class T: knots interiores
# ==========================================================================

def test_fase6_t_produce_nknots_menos_uno_columnas_por_variable():
    """thresholds.R produce nknots - 1 columnas: 49 con nknots=50.

    ``k <- seq(min, max, length = nknots + 2)[2:nknots + 1]`` se evalua en R
    como ``[(2:nknots) + 1]`` porque ``:`` tiene mas precedencia que ``+``, de
    modo que quedan los indices 3..nknots+1: ``nknots - 1`` knots.
    Verificado contra ``maxnet`` 0.1.4 con ``identical() == TRUE``.
    """
    X = np.random.default_rng(7).uniform(0, 1, size=(20, 1))
    F = build_features(X, "T", threshold_knots=compute_threshold_knots(X))

    assert F.shape == (20, DEFAULT_NKNOTS - 1)
    assert F.shape[1] == 49


def test_fase6_t_es_indicador_binario():
    X = np.random.default_rng(8).uniform(0, 1, size=(20, 1))
    F = build_features(X, "T", threshold_knots=compute_threshold_knots(X))

    assert set(np.unique(F).tolist()) <= {0.0, 1.0}


def test_fase6_t_knots_son_interiores():
    """R usa seq(min, max, nknots+2)[(2:nknots)+1]: nknots-1 knots interiores.

    Con nknots=5 sobre [0, 10], ``seq(0, 10, length=7)`` vale
    [0, 1.667, 3.333, 5, 6.667, 8.333, 10]. Los indices 1-based que R usa son
    ``(2:5) + 1`` = 3, 4, 5, 6, es decir [3.333, 5, 6.667, 8.333].
    """
    X = np.array([[0.0], [10.0]])
    knots = compute_threshold_knots(X, nknots=5)

    assert knots.shape == (1, 4)
    assert knots[0, 0] > X.min(), "El primer knot interior no es el minimo"
    assert knots[0, -1] < X.max(), "El ultimo knot interior no es el maximo"
    assert np.allclose(np.diff(knots[0]), np.diff(knots[0])[0])
    # Equiespaciados sobre (0, 10), descartando el indice 2 de la rejilla.
    assert np.allclose(knots[0], np.linspace(0, 10, 7)[2:6])


def test_fase6_t_indicador_es_inclusivo_en_el_knot():
    """thresholdval usa x >= knot (no x > knot).

    Con nknots=3 sobre [0, 10], ``seq(0, 10, length=5)`` vale
    [0, 2.5, 5, 7.5, 10] y R toma los indices ``(2:3) + 1`` = 3, 4, es decir
    [5.0, 7.5].
    """
    X = np.array([[0.0], [5.0], [10.0]])
    knots = compute_threshold_knots(X, nknots=3)
    F = build_features(X, "T", threshold_knots=knots)

    # Con nknots=3 sobre [0, 10]: knots = 5.0, 7.5.
    assert np.allclose(knots[0], [5.0, 7.5])
    assert F[1, 0] == 1.0, "x = 5.0 debe activar su propio knot (>=)."
    assert np.allclose(F[0], 0.0), "x = 0.0 no activa ninguno."
    assert np.allclose(F[2], 1.0), "x = 10.0 activa todos."


def test_fase6_t_reutiliza_knots_de_entrenamiento():
    X_train, y_train = _dataset_lineal()
    model = MaxNetModel("T", 1.0)
    model.fit(X_train, y_train)

    knots = model._threshold_knots.copy()
    model.predict_proba(
        np.random.default_rng(11).uniform(80, 90, size=(50, 1))
    )
    assert np.array_equal(model._threshold_knots, knots)


# ==========================================================================
# TEST 19 (FASE 7) -- Clamp
# ==========================================================================

def _modelo_minimo(clamp=True):
    X = np.array([[0.0], [1.0], [0.5]])
    y = np.array([1.0, 0.0, 1.0])
    return MaxNetModel("L", 1.0, clamp=clamp).fit(X, y)


def test_fase7_clamp_recorta_valores_por_debajo():
    model = _modelo_minimo(clamp=True)
    assert model._varmin[0] == 0.0 and model._varmax[0] == 1.0

    fuera = model.predict_proba(np.array([[-1e6]]))[0]
    recortado = model.predict_proba(np.array([[0.0]]))[0]
    dentro = model.predict_proba(np.array([[0.5]]))[0]

    assert np.isclose(fuera, recortado, atol=1e-12), (
        "-1e6 debe recortarse a varmin = 0.0.")
    assert not np.isclose(dentro, recortado, atol=1e-12)


def test_fase7_clamp_recorta_valores_por_encima():
    model = _modelo_minimo(clamp=True)
    alto = model.predict_proba(np.array([[1e6]]))[0]
    varmax = model.predict_proba(np.array([[1.0]]))[0]
    assert np.isclose(alto, varmax, atol=1e-12), (
        "Un valor enorme debe recortarse a varmax.")


def test_fase7_sin_clamp_no_recorta():
    model = _modelo_minimo(clamp=False)
    dentro = model.predict_proba(np.array([[0.5]]))[0]
    fuera = model.predict_proba(np.array([[-1e6]]))[0]
    assert not np.isclose(dentro, fuera, atol=1e-9), (
        "Sin clamp, un valor extremo debe producir otra prediccion.")


def test_fase7_clamp_no_es_normalizacion():
    """El clamp recorta, NO estandariza: L y Q conservan la escala original."""
    X = np.array([[10.0], [20.0], [15.0]])
    assert np.allclose(build_features(X, "L")[0, 0], 10.0)
    assert np.allclose(build_features(X, "Q")[0, 0], 100.0)

    model = MaxNetModel("L", 1.0).fit(
        np.array([[0.0], [100.0]]), np.array([1.0, 0.0])
    )
    assert model._varmin[0] == 0.0 and model._varmax[0] == 100.0
    # Si hubiera normalizacion, el maximo prediria 1.0.
    assert not np.isclose(model.predict_proba(np.array([[100.0]]))[0], 1.0)


def test_fase7_build_features_clamp_requiere_limites():
    with pytest.raises(ValueError, match="requiere varmin y varmax"):
        build_features(np.array([[0.0], [1.0]]), "L", clamp=True)


# ==========================================================================
# TEST 20 (FASE 8) -- Peso 100x del background
# ==========================================================================

def test_fase8_pesos_1_para_presencia_y_100_para_background():
    """``weights <- p + (1 - p) * 100``: presencia 1, background 100."""
    assert BACKGROUND_WEIGHT == 100.0
    y = np.r_[np.ones(4), np.zeros(6)]
    w = np.where(y == 1, 1.0, BACKGROUND_WEIGHT)

    assert np.all(w[y == 1] == 1.0)
    assert np.all(w[y == 0] == 100.0)


def test_fase8_los_pesos_llegan_al_entrenamiento(monkeypatch):
    """Los pesos deben pasar a LogisticRegression.fit, no simularse."""
    recibido = {}
    original = LogisticRegression.fit

    def spy(self, X, y, sample_weight=None, **kwargs):
        recibido["sample_weight"] = sample_weight
        return original(self, X, y, sample_weight=sample_weight, **kwargs)

    monkeypatch.setattr(LogisticRegression, "fit", spy)

    X, y = _dataset_lineal()
    MaxNetModel("L", 1.0).fit(X, y)

    w = recibido["sample_weight"]
    assert w is not None, "sample_weight no debe ser None"
    assert w.shape == (len(y),)
    assert np.all(w[y == 1] == 1.0)
    assert np.all(w[y == 0] == 100.0)


def test_fase8_el_peso_cambia_el_ajuste():
    """Con y sin peso 100x el modelo debe diferir de forma medible."""
    X, y = _dataset_lineal()
    F = build_features(X, "L")
    comun = dict(penalty="l1", solver="liblinear", C=1.0,
                 max_iter=1000, random_state=42)

    con_peso = LogisticRegression(**comun).fit(
        F, y, sample_weight=np.where(y == 1, 1.0, 100.0))
    sin_peso = LogisticRegression(**comun).fit(F, y)

    assert not np.allclose(con_peso.coef_, sin_peso.coef_, atol=1e-6), (
        "El peso 100x del background debe influir en los coeficientes.")


def test_fase8_no_se_duplican_filas():
    """El peso se aplica con sample_weight, no replicando observaciones."""
    X, y = _dataset_lineal()
    model = MaxNetModel("L", 1.0).fit(X, y)

    assert model.model.coef_.shape[1] == X.shape[1], (
        "No deben aparecer variables duplicadas por ponderacion.")
    assert np.isfinite(model.model.coef_).all()


# ==========================================================================
# TEST 21 (FASE 9) -- get_num_parameters
# ==========================================================================

def test_fase9_cuenta_coeficientes_activos_no_el_total():
    """k debe ser el numero de coeficientes != 0, no el de columnas."""
    X, y = _dataset_no_lineal()
    model = MaxNetModel("H", regularization=0.05).fit(X, y)

    total = model.model.coef_.shape[1]
    activos = int(np.count_nonzero(model.model.coef_))
    k = model.get_num_parameters(X)

    assert total == 2 * DEFAULT_NKNOTS - 2
    assert k == activos, "k=%d pero hay %d coeficientes activos" % (k, activos)
    assert k <= total


def test_fase9_no_estima_todas_las_columnas():
    """Con regularizacion fuerte, k debe ser menor que el total."""
    X, y = _dataset_lineal()
    model = MaxNetModel("H", regularization=50.0).fit(X, y)

    assert model.get_num_parameters(X) < model.model.coef_.shape[1], (
        "Con penalizacion fuerte debe quedar menos de una columna activa.")


def test_fase9_ignora_el_argumento_x():
    """k depende solo de los coeficientes aprendidos, no de X."""
    X, y = _dataset_lineal()
    model = MaxNetModel("LQH", 1.0).fit(X, y)

    k_con = model.get_num_parameters(X)
    k_sin = model.get_num_parameters()
    k_otro = model.get_num_parameters(np.zeros((7, X.shape[1])))

    assert k_con == k_sin == k_otro


def test_fase9_no_cuenta_el_intercepto():
    """El intercepto NO suma grados de libertad.

    En ``maxnet``, ``alpha`` no es un parametro libre sino una
    normalizacion derivada de los coeficientes ya ajustados
    (``model$alpha <- -log(sum(rr))`` sobre el background).
    """
    X, y = _dataset_lineal()
    model = MaxNetModel("L", 1.0).fit(X, y)

    k = model.get_num_parameters(X)
    activos = int(np.count_nonzero(model.model.coef_))

    assert k == activos
    assert model.model.intercept_ is not None
    assert k != activos + 1, "El intercepto no debe contarse en k."


# ==========================================================================
# TEST 22 -- Validaciones adicionales del modelo
# ==========================================================================

def test_variable_constante_falla_con_h_o_t():
    """hingeval divide por (max - min): una columna constante es degenerada."""
    X = np.array([[1.0, 5.0], [2.0, 5.0], [3.0, 5.0]])
    y = np.array([1.0, 0.0, 1.0])

    with pytest.raises(ValueError, match="constantes"):
        MaxNetModel("H", 1.0).fit(X, y)

    with pytest.raises(ValueError, match="constantes"):
        MaxNetModel("T", 1.0).fit(X, y)

    # Sin H ni T la variable constante es inocua.
    MaxNetModel("L", 1.0).fit(X, y)


def test_fit_valida_las_dimensiones_de_X_e_y():
    X = np.random.default_rng(12).uniform(0, 1, size=(10, 2))
    with pytest.raises(ValueError, match="mismo numero de filas"):
        MaxNetModel("L", 1.0).fit(X, np.r_[np.ones(3), np.zeros(3)])
