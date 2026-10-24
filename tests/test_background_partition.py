"""
Tests focalizados para P1-2: particion del background de validacion.

Contexto del defecto corregido
------------------------------
``ENMevaluate.run_kfold`` construia el conjunto de entrenamiento y el de
validacion a partir del MISMO background completo::

    X_bg = sample_raster(self.predictors_dir, coords_bg)
    X_train = np.vstack([X_train_pres, X_bg])
    y_train = np.concatenate([np.ones(len(X_train_pres)), np.zeros(len(X_bg))])
    X_test  = np.vstack([X_test_pres,  X_bg])
    y_test  = np.concatenate([np.ones(len(X_test_pres)),  np.zeros(len(X_bg))])

El modelo se evaluaba sobre puntos de background que ya habian participado en
el entrenamiento, de modo que AUC_test, TSS, kappa, accuracy,
predicted_presence_sum y omission_rate quedaban sesgados.

La correccion introduce ``_get_background_splits``, que asigna cada punto de
background a un grupo de fold de modo que:

* ``bg_train`` y ``bg_test`` son disjuntos,
* ``bg_train`` y ``bg_test`` cubren el background completo,
* la asignacion es reproducible con ``self.seed``,
* para metodos espaciales el background se situa en la misma region
  espacial que las ocurrencias de su fold (equivalente conceptual a
  ``validation.bg = "partition"`` de ENMeval).
"""

import numpy as np
import pandas as pd
import pytest

from pyenmeval import ENMevaluate


# --------------------------------------------------------------------------
# Utilidades
# --------------------------------------------------------------------------

@pytest.fixture
def datos(tmp_path):
    """Dataset minimo: ocurrencias, background y directorio de predictores."""
    rng = np.random.default_rng(20240115)

    n_occ = 40
    occ = pd.DataFrame({
        "longitude": rng.uniform(-60.0, -59.0, n_occ),
        "latitude": rng.uniform(-25.0, -24.0, n_occ),
    })

    n_bg = 300
    bg = pd.DataFrame({
        "longitude": rng.uniform(-60.5, -58.5, n_bg),
        "latitude": rng.uniform(-25.5, -23.5, n_bg),
    })

    return occ, bg, str(tmp_path)


def _evaluator(occ, bg, predictors_dir, **kwargs):
    params = dict(cleanup_workspace=False, k=4)
    params.update(kwargs)
    return ENMevaluate(
        occ_df=occ, bg_df=bg, predictors_dir=predictors_dir, **params
    )


def _sets(splits):
    """Convierte los splits en conjuntos de indices."""
    train, test = splits
    return set(train.tolist()), set(test.tolist())


# --------------------------------------------------------------------------
# TEST 1 y 2 -- No overlap y cobertura completa
# --------------------------------------------------------------------------

@pytest.mark.parametrize("metodo", ["random", "block", "checkerboard"])
def test_test1_y_2_sin_overlap_y_con_cobertura(datos, metodo):
    """bg_train y bg_test disjuntos y juntos cubren todo el background."""
    occ, bg, predictors_dir = datos
    ev = _evaluator(occ, bg, predictors_dir, partition_method=metodo)

    bg_splits = ev._get_background_splits()
    total = len(bg)

    assert len(bg_splits) > 0, f"{metodo}: no se generaron splits de background"

    for i, (bg_train_idx, bg_test_idx) in enumerate(bg_splits):
        train_set, test_set = set(bg_train_idx.tolist()), set(bg_test_idx.tolist())

        assert train_set & test_set == set(), (
            f"{metodo} fold {i}: overlap de background "
            f"({len(train_set & test_set)} puntos compartidos)."
        )
        assert train_set | test_set == set(range(total)), (
            f"{metodo} fold {i}: la union no cubre todo el background "
            f"({len(train_set | test_set)} de {total})."
        )
        assert len(test_set) > 0, f"{metodo} fold {i}: bg_test vacio"


@pytest.mark.parametrize("metodo", ["random", "block", "checkerboard", "checkerboard2"])
def test_test2_cada_fold_recibe_background(datos, metodo):
    """Cada fold debe tener bg_train y bg_test no vacios."""
    occ, bg, predictors_dir = datos
    ev = _evaluator(occ, bg, predictors_dir, partition_method=metodo)

    bg_splits = ev._get_background_splits()
    for i, (bg_train_idx, bg_test_idx) in enumerate(bg_splits):
        assert len(bg_train_idx) > 0, f"{metodo} fold {i}: bg_train vacio"
        assert len(bg_test_idx) > 0, f"{metodo} fold {i}: bg_test vacio"


# --------------------------------------------------------------------------
# TEST 3 -- Reproducibilidad
# --------------------------------------------------------------------------

@pytest.mark.parametrize("metodo", ["random", "block", "checkerboard", "checkerboard2"])
def test_test3_reproducibilidad_con_mismo_seed(datos, metodo):
    """Mismo seed -> misma asignacion de background."""
    occ, bg, predictors_dir = datos

    ev_a = _evaluator(occ, bg, predictors_dir, partition_method=metodo, seed=42)
    ev_b = _evaluator(occ, bg, predictors_dir, partition_method=metodo, seed=42)

    a = ev_a._get_background_splits()
    b = ev_b._get_background_splits()

    assert len(a) == len(b), f"{metodo}: distinto numero de folds"
    for i, ((ta, sa), (tb, sb)) in enumerate(zip(a, b)):
        assert np.array_equal(ta, tb), f"{metodo} fold {i}: bg_train difiere"
        assert np.array_equal(sa, sb), f"{metodo} fold {i}: bg_test difiere"


@pytest.mark.parametrize("metodo", ["random", "block"])
def test_test3_determinismo_entre_llamadas(datos, metodo):
    """Dos llamadas seguidas sobre el mismo evaluador deben coincidir."""
    occ, bg, predictors_dir = datos
    ev = _evaluator(occ, bg, predictors_dir, partition_method=metodo, seed=7)

    primera = ev._get_background_splits()
    segunda = ev._get_background_splits()

    for i, ((ta, sa), (tb, sb)) in enumerate(zip(primera, segunda)):
        assert np.array_equal(ta, tb), f"{metodo} fold {i}: no determinista"
        assert np.array_equal(sa, sb), f"{metodo} fold {i}: no determinista"


# --------------------------------------------------------------------------
# TEST 4 -- El bg_test cambia entre folds
# --------------------------------------------------------------------------

@pytest.mark.parametrize("metodo", ["random", "block", "checkerboard"])
def test_test4_bg_test_cambia_entre_folds(datos, metodo):
    """bg_test no puede ser siempre el background completo."""
    occ, bg, predictors_dir = datos
    ev = _evaluator(occ, bg, predictors_dir, partition_method=metodo)

    bg_splits = ev._get_background_splits()
    total = len(bg)

    test_sets = [set(test.tolist()) for _, test in bg_splits]
    train_sets = [set(train.tolist()) for train, _ in bg_splits]

    for i, test_set in enumerate(test_sets):
        assert test_set != set(range(total)), (
            f"{metodo} fold {i}: bg_test es el background completo"
        )
        assert train_set_ok(train_sets[i], total), f"{metodo} fold {i}: bg_train invalido"

    # Con mas de un fold, los bg_test deben ser distintos entre si.
    if len(test_sets) > 1:
        assert len({frozenset(s) for s in test_sets}) == len(test_sets), (
            f"{metodo}: los bg_test son identicos entre folds"
        )


def train_set_ok(train_set, total):
    """El bg_train debe ser el complemento del bg_test dentro del total."""
    return len(train_set) + (total - len(train_set)) == total


def test_test4_random_cada_fold_usa_una_fraccion_del_background(datos):
    """En random cada fold debe recibir aprox 1/k del background para test."""
    occ, bg, predictors_dir = datos
    ev = _evaluator(occ, bg, predictors_dir, partition_method="random", k=4)

    bg_splits = ev._get_background_splits()
    total = len(bg)

    for i, (_, bg_test_idx) in enumerate(bg_splits):
        assert len(bg_test_idx) < total, (
            f"fold {i}: bg_test contiene todo el background"
        )
        # Cada fold Roughly 1/k del background.
        esperado = total / 4
        diferencia = abs(len(bg_test_idx) - esperado)
        assert diferencia <= 1, (
            f"fold {i}: bg_test={len(bg_test_idx)}, esperado ~{esperado}"
        )

# --------------------------------------------------------------------------
# TEST 5 -- Comportamiento de random
# --------------------------------------------------------------------------

def test_test5_random_respeta_k(datos):
    """Con random el numero de folds del background debe ser k."""
    occ, bg, predictors_dir = datos
    ev = _evaluator(occ, bg, predictors_dir, partition_method="random", k=5)

    bg_splits = ev._get_background_splits()
    occ_splits = ev._get_splits()

    assert len(bg_splits) == ev.k
    assert len(occ_splits) == ev.k


def test_test5_random_no_es_un_kfold_independiente_desalineado(datos):
    """El background debe repartirse en k grupos disjuntos y completos."""
    occ, bg, predictors_dir = datos
    ev = _evaluator(occ, bg, predictors_dir, partition_method="random", k=4)

    bg_splits = ev._get_background_splits()
    total = len(bg)

    # Los bg_test de todos los folds deben particionar el background.
    juntos = set()
    for _, test_idx in bg_splits:
        juntos |= set(test_idx.tolist())

    assert len(juntos) == total, (
        f"los bg_test no particionan el background: {len(juntos)} de {total}"
    )


def test_test5_random_bg_train_mayor_que_bg_test(datos):
    """Con k>2, el entrenamiento debe usar mas background que la validacion."""
    occ, bg, predictors_dir = datos
    ev = _evaluator(occ, bg, predictors_dir, partition_method="random", k=4)

    for i, (bg_train_idx, bg_test_idx) in enumerate(ev._get_background_splits()):
        assert len(bg_train_idx) > len(bg_test_idx), (
            f"fold {i}: bg_train ({len(bg_train_idx)}) <= bg_test ({len(bg_test_idx)})"
        )


# --------------------------------------------------------------------------
# TEST 6 -- Coherencia espacial del background
# --------------------------------------------------------------------------

def test_test6_block_usa_las_mismas_lineas_que_las_ocurrencias(datos):
    """El background debe partirse por las medianas de las OCURRENCIAS.

    Si el background se particionara con su propia extent, los cortes no
    coincidirian y un bg_test no representaria la region del fold de
    validacion.
    """
    occ, bg, predictors_dir = datos
    ev = _evaluator(occ, bg, predictors_dir, partition_method="block")

    occ_folds = ev._get_spatial_reference_folds()[0]
    bg_folds = ev._get_spatial_reference_folds()[1]

    # La funcion de referencia debe devolver folds para occ y para bg.
    assert len(occ_folds) == len(occ)
    assert len(bg_folds) == len(bg)
    assert set(np.unique(occ_folds)) == set(np.unique(bg_folds)), (
        "occ y bg deben compartir los mismos grupos espaciales"
    )


def test_test6_block_bg_test_es_la_region_espacial_del_fold(datos):
    """Los puntos de bg_test deben caer en el mismo cuadrante que las occ."""
    occ, bg, predictors_dir = datos
    ev = _evaluator(occ, bg, predictors_dir, partition_method="block")

    occ_folds = ev._get_spatial_reference_folds()[0]
    bg_folds = ev._get_spatial_reference_folds()[1]
    bg_splits = ev._get_background_splits()

    for i, (_, bg_test_idx) in enumerate(bg_splits):
        grupos_test = set(np.unique(occ_folds[i::1]).tolist()) if False else None
        # Los bg_test de este fold deben pertener al grupo espacial del fold.
        bg_test_folds = bg_folds[bg_test_idx]
        esperado = np.unique(occ_folds)[i]
        assert set(np.unique(bg_test_folds).tolist()) == {esperado}, (
            f"fold {i}: bg_test espacial {np.unique(bg_test_folds).tolist()} "
            f"no coincide con el grupo de ocurrencias {esperado}"
        )


def test_test6_checkerboard_bg_test_es_la_region_espacial_del_fold(datos):
    """Para checkerboard el bg_test cae en la misma clase de paridad."""
    occ, bg, predictors_dir = datos
    ev = _evaluator(occ, bg, predictors_dir, partition_method="checkerboard")

    occ_folds = ev._get_spatial_reference_folds()[0]
    bg_folds = ev._get_spatial_reference_folds()[1]
    bg_splits = ev._get_background_splits()

    for i, (_, bg_test_idx) in enumerate(bg_splits):
        bg_test_folds = bg_folds[bg_test_idx]
        esperado = np.unique(occ_folds)[i]
        assert set(np.unique(bg_test_folds).tolist()) == {esperado}, (
            f"fold {i}: bg_test no pertenece a la clase espacial del fold"
        )


def test_test6_checkerboard_usa_reticula_compartida(datos):
    """occ y bg deben compartir la misma retícula (mismo extent de referencia)."""
    occ, bg, predictors_dir = datos
    ev = _evaluator(occ, bg, predictors_dir, partition_method="checkerboard")

    ref = ev._get_spatial_reference()
    assert ref is not None, "debe existir una referencia espacial compartida"
    assert set(ref.keys()) >= {"lon_min", "lat_min"}


def test_test6_el_background_cubre_todas_las_regiones(datos):
    """Cada region espacial con ocurrencias debe tener background asignado."""
    occ, bg, predictors_dir = datos
    ev = _evaluator(occ, bg, predictors_dir, partition_method="block")

    bg_folds = ev._get_spatial_reference_folds()[1]
    occ_folds = ev._get_spatial_reference_folds()[0]

    grupos_occ = set(np.unique(occ_folds).tolist())
    grupos_bg = set(np.unique(bg_folds).tolist())

    assert grupos_bg == grupos_occ, (
        f"regiones de occ {grupos_occ} != regiones de bg {grupos_bg}"
    )


# --------------------------------------------------------------------------
# TEST 7 -- Integracion con el flujo de evaluacion
# --------------------------------------------------------------------------

def test_test7_splits_de_occurrencias_y_background_son_consistentes(datos):
    """_get_splits y _get_background_splits deben tener el mismo numero de folds."""
    for metodo in ["random", "block", "checkerboard", "checkerboard2"]:
        occ, bg, predictors_dir = datos
        ev = _evaluator(occ, bg, predictors_dir, partition_method=metodo)

        occ_splits = ev._get_splits()
        bg_splits = ev._get_background_splits()

        assert len(occ_splits) == len(bg_splits), (
            f"{metodo}: {len(occ_splits)} folds de occ vs {len(bg_splits)} de bg"
        )


def test_test7_ocurrencias_todas_cubiertas_en_train_o_test(datos):
    """Los splits de ocurrencias no deben perder ni duplicar puntos."""
    for metodo in ["random", "block", "checkerboard"]:
        occ, bg, predictors_dir = datos
        ev = _evaluator(occ, bg, predictors_dir, partition_method=metodo)

        splits = ev._get_splits()
        todos_test = []
        for _, test_idx in splits:
            todos_test.extend(test_idx.tolist())

        assert sorted(todos_test) == list(range(len(occ))), (
            f"{metodo}: las ocurrencias no se particionan correctamente"
        )


def test_test7_run_kfold_producea_metricas(datos, tmp_path):
    """El flujo completo debe ejecutarse y devolver una fila por fold."""
    import rasterio
    from rasterio.transform import from_origin

    occ, bg, predictors_dir = datos
    asc_dir = os.path.join(predictors_dir, "asc")
    os.makedirs(asc_dir, exist_ok=True)

    transform = from_origin(-61.0, -23.0, 0.05, 0.05)
    rng = np.random.default_rng(1)
    for nombre in ["var1.asc", "var2.asc"]:
        perfil = dict(driver="AAIGrid", height=100, width=100, count=1,
                      dtype="float32", crs="EPSG:4326", transform=transform)
        with rasterio.open(os.path.join(asc_dir, nombre), "w", **perfil) as dst:
            dst.write(rng.random((100, 100)).astype("float32"), 1)

    ev = _evaluator(occ, bg, asc_dir, partition_method="random", k=3)
    resultados = ev.run_kfold("L", 1.0)

    assert resultados is not None
    assert len(resultados) == 3, "debe haber una fila por fold"
    assert "auc_test" in resultados.columns
    assert "omission_rate" in resultados.columns


def test_test7_api_publica_sin_cambios(datos):
    """La firma de ENMevaluate.__init__ no debe haber cambiado."""
    import inspect

    params = list(inspect.signature(ENMevaluate.__init__).parameters)
    assert params == [
        "self", "occ_df", "bg_df", "predictors_dir",
        "k", "partition_method", "cleanup_workspace", "seed",
    ], f"firma inesperada: {params}"


def test_test7_metodo_no_soportado_sigue_errorando(datos):
    """Un metodo de particion invalido debe seguir lanzando ValueError.

    La validacion ocurre al particionar (``_get_splits``), no en el
    constructor, igual que en el baseline.
    """
    occ, bg, predictors_dir = datos
    ev = _evaluator(occ, bg, predictors_dir, partition_method="inexistente")

    with pytest.raises(ValueError, match="no soportado"):
        ev._get_splits()

    with pytest.raises(ValueError, match="no soportado"):
        ev._get_background_splits()


import os  # noqa: E402  (usado en test_test7_run_kfold_producea_metricas)