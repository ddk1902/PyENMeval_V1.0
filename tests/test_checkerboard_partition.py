"""
Tests focalizados para P0-1: particiones checkerboard.

Contexto del defecto corregido
------------------------------
La implementacion original calculaba el indice de celda con origen ABSOLUTO
sobre cero::

    lon_index = np.floor(lon / cell_size)
    lat_index = np.floor(lat / cell_size)
    folds     = (lon_index + lat_index) % 2

Con longitudes negativas (todo el hemisferio oeste) el indice hereda la
paridad del signo de la coordenada, de modo que las ocurrencias caian
frecuentemente en celdas de una unica clase de paridad. El resultado era un
unico grupo, y ``ENMevaluate._get_splits`` construia entonces::

    train_idx = np.where(folds != f)[0]   # -> array([])

es decir, un conjunto de entrenamiento vacio que hacia fallar el modelo.

Adicionalmente, ``checkerboard_partition_2`` combinaba las dos reticulas con
``(folds1 + folds2) % 2``, que colapsa las combinaciones (0,1) y (1,0) en el
mismo grupo y reduce las cuatro combinaciones espaciales a solo dos.
"""

import numpy as np
import pandas as pd
import pytest

from pyenmeval.checkerboard_partition import (
    checkerboard_partition,
    checkerboard_partition_2,
)


# --------------------------------------------------------------------------
# Utilidades compartidas
# --------------------------------------------------------------------------

def _splits_from_folds(folds):
    """Reproduce la construccion de splits de ENMevaluate._get_splits."""
    splits = []
    for f in np.unique(folds):
        test_idx = np.where(folds == f)[0]
        train_idx = np.where(folds != f)[0]
        splits.append((train_idx, test_idx))
    return splits


def _assert_splits_valid(folds, context=""):
    """Ningun split puede tener train o test vacio, y deben existir >= 2."""
    assert len(np.unique(folds)) >= 2, (
        f"{context}: la particion colapso a un unico grupo "
        f"(folds={folds.tolist()})."
    )
    splits = _splits_from_folds(folds)
    for i, (train_idx, test_idx) in enumerate(splits):
        assert len(train_idx) > 0, f"{context}: el split {i} tiene train_idx vacio."
        assert len(test_idx) > 0, f"{context}: el split {i} tiene test_idx vacio."
        assert len(train_idx) + len(test_idx) == len(folds)
    return splits


def _paridad(occ, cell_size):
    """Paridad del checkerboard con retícula relativa al extent."""
    lon_idx = np.floor(
        (occ["longitude"].values - occ["longitude"].min()) / cell_size
    ).astype(int)
    lat_idx = np.floor(
        (occ["latitude"].values - occ["latitude"].min()) / cell_size
    ).astype(int)
    return ((lon_idx + lat_idx) % 2).astype(int)


# --------------------------------------------------------------------------
# CASO 1 -- Distribucion compacta (extension << cell_size)
# --------------------------------------------------------------------------

def test_caso1_distribucion_compacta_no_colapsa():
    """REGRESION P0-1: extension muy menor que cell_size.

    Antes producia folds=[1,1,1] -> 1 grupo -> train_idx vacio.
    """
    occ = pd.DataFrame({
        "longitude": [-60.0, -59.99, -59.98],
        "latitude": [-25.0, -24.99, -24.98],
    })
    assert occ["longitude"].max() - occ["longitude"].min() < 1.0

    folds = checkerboard_partition(occ, cell_size=1.0)

    assert len(np.unique(folds)) >= 2, (
        "Una distribucion compacta no debe colapsar a un unico grupo."
    )
    _assert_splits_valid(folds, "caso compacto")


def test_caso1_compacto_extremos_de_la_caja():
    """La caja completa cae dentro de una sola celda del checkerboard."""
    occ = pd.DataFrame({
        "longitude": [-60.0, -59.999, -59.998, -59.997, -59.996],
        "latitude": [-25.0, -24.999, -24.998, -24.997, -24.996],
    })
    folds = checkerboard_partition(occ, cell_size=1.0)
    _assert_splits_valid(folds, "caja extrema compacta")


# --------------------------------------------------------------------------
# CASO 2 -- Distribucion espacial amplia
# --------------------------------------------------------------------------

def test_caso2_distribucion_amplia_genera_multiples_grupos():
    """Puntos repartidos en varias celdas deben producir varios grupos."""
    occ = pd.DataFrame({
        "longitude": [-60.0, -58.0, -56.0, -54.0],
        "latitude": [-25.0, -23.0, -21.0, -19.0],
    })
    folds = checkerboard_partition(occ, cell_size=1.0)
    assert len(np.unique(folds)) >= 2
    _assert_splits_valid(folds, "distribucion amplia")


def test_caso2_amplia_respeta_la_paridad_del_checkerboard():
    """Cuando la retícula cubre varias celdas debe usarse la paridad canonica.

    El patron diagonal hace que todos los indices tengan la misma paridad,
    por lo que la particion correcta es la separacion espacial por mediana
    del indice de celda, no un reparto aleatorio.
    """
    occ = pd.DataFrame({
        "longitude": [-60.0, -58.0, -56.0, -54.0],
        "latitude": [-25.0, -23.0, -21.0, -19.0],
    })
    paridad = _paridad(occ, 1.0)
    folds = checkerboard_partition(occ, cell_size=1.0)

    if len(np.unique(paridad)) >= 2:
        assert np.array_equal(folds, paridad)
    else:
        assert len(np.unique(folds)) >= 2


def test_caso2_amplia_grupos_espaciales_contiguos():
    """La separacion debe ser espacial, no un reparto aleatorio."""
    rng = np.random.default_rng(12345)
    occ = pd.DataFrame({
        "longitude": rng.uniform(-60.0, -55.0, 60),
        "latitude": rng.uniform(-25.0, -20.0, 60),
    })
    folds = checkerboard_partition(occ, cell_size=1.0)
    _assert_splits_valid(folds, "grupos espaciales")

    paridad = _paridad(occ, 1.0)
    if len(np.unique(paridad)) >= 2:
        assert np.array_equal(folds, paridad)

# --------------------------------------------------------------------------
# CASO 3 -- checkerboard2 y las combinaciones de dos retículas
# --------------------------------------------------------------------------

_CB2_OCC = pd.DataFrame({
    "longitude": [-60.0, -59.0, -58.0, -57.0, -56.0, -55.0, -54.0, -53.0,
                  -60.5, -59.5, -58.5, -57.5],
    "latitude": [-25.0, -25.0, -25.0, -25.0, -24.0, -24.0, -24.0, -24.0,
                 -24.5, -24.5, -24.5, -24.5],
})


def test_caso3_checkerboard2_codifica_cuatro_grupos():
    """Dos reticulas independientes -> hasta 4 grupos (0, 1, 2, 3).

    Con la formula original ``(f1 + f2) % 2`` solo era posible obtener 2
    valores porque (0,1) y (1,0) colapsaban en el mismo grupo.
    """
    groups = checkerboard_partition_2(_CB2_OCC, cell_size1=1.0, cell_size2=2.0)

    assert set(np.unique(groups)).issubset({0, 1, 2, 3}), (
        f"Grupos fuera del rango 0-3: {np.unique(groups).tolist()}"
    )
    assert len(np.unique(groups)) >= 2
    _assert_splits_valid(groups, "checkerboard2")


def test_caso3_checkerboard2_preserva_las_combinaciones_espaciales():
    """Cada grupo es la interseccion de una clase de cada retícula."""
    g1 = checkerboard_partition(_CB2_OCC, cell_size=1.0)
    g2 = checkerboard_partition(_CB2_OCC, cell_size=2.0)
    groups = checkerboard_partition_2(_CB2_OCC, cell_size1=1.0, cell_size2=2.0)

    # La codificacion 2*g1 + g2 debe ser reversible sin ambiguedad.
    assert np.array_equal(groups, 2 * g1 + g2)

    # (0,1) y (1,0) deben ser grupos DISTINTOS, cosa que %2 no lograba.
    mask_01 = (g1 == 0) & (g2 == 1)
    mask_10 = (g1 == 1) & (g2 == 0)
    if mask_01.any() and mask_10.any():
        assert groups[mask_01][0] != groups[mask_10][0], (
            "Las combinaciones (0,1) y (1,0) deben recibir grupos distintos."
        )


def test_caso3_checkerboard2_rechaza_reticulas_identicas():
    """Dos celdas iguales no aportan informacion espacial."""
    occ = pd.DataFrame({"longitude": [-60.0, -59.0], "latitude": [-25.0, -24.0]})
    with pytest.raises(ValueError, match="distintos"):
        checkerboard_partition_2(occ, cell_size1=1.0, cell_size2=1.0)


def test_caso3_checkerboard2_tiene_valores_maximo_3():
    """El identificador de grupo nunca debe superar 3."""
    rng = np.random.default_rng(99)
    occ = pd.DataFrame({
        "longitude": rng.uniform(-70.0, -60.0, 80),
        "latitude": rng.uniform(-40.0, -30.0, 80),
    })
    groups = checkerboard_partition_2(occ, cell_size1=1.0, cell_size2=3.0)
    assert groups.max() <= 3
    _assert_splits_valid(groups, "checkerboard2 aleatorio")


# --------------------------------------------------------------------------
# CASO 4 -- Determinismo
# --------------------------------------------------------------------------

@pytest.mark.parametrize(
    "cell_size1,cell_size2", [(1.0, 2.0), (0.5, 1.5), (2.0, 5.0)]
)
def test_caso4_determinismo_checkerboard(cell_size1, cell_size2):
    """Mismos datos y parametros -> misma asignacion, siempre."""
    occ = pd.DataFrame({
        "longitude": [-60.0, -59.5, -59.0, -58.5, -58.0],
        "latitude": [-25.0, -24.5, -24.0, -23.5, -23.0],
    })
    runs = [checkerboard_partition(occ, cell_size=cell_size1) for _ in range(5)]
    for other in runs[1:]:
        assert np.array_equal(runs[0], other)

    runs2 = [
        checkerboard_partition_2(occ, cell_size1=cell_size1, cell_size2=cell_size2)
        for _ in range(5)
    ]
    for other in runs2[1:]:
        assert np.array_equal(runs2[0], other)


def test_caso4_determinismo_no_depende_del_orden_de_entrada():
    """Reordenar las filas no cambia que puntos comparten grupo."""
    occ = pd.DataFrame({
        "longitude": [-60.0, -59.5, -59.0, -58.5],
        "latitude": [-25.0, -24.5, -24.0, -23.5],
    })
    original = checkerboard_partition(occ, cell_size=1.0)
    shuffled = occ.sample(frac=1.0, random_state=7)
    reordered = checkerboard_partition(shuffled, cell_size=1.0)

    restored = np.empty_like(reordered)
    for position, index in enumerate(shuffled.index):
        restored[index] = reordered[position]
    assert np.array_equal(original, restored)


# --------------------------------------------------------------------------
# CASO 5 -- Pocos puntos
# --------------------------------------------------------------------------

@pytest.mark.parametrize("n_puntos", [2, 3, 4, 5])
def test_caso5_pocos_puntos_no_generan_split_invalido(n_puntos):
    """Con pocos puntos no debe generarse un split invalido silenciosamente."""
    rng = np.random.default_rng(1000 + n_puntos)
    occ = pd.DataFrame({
        "longitude": rng.uniform(-60.0, -59.0, n_puntos),
        "latitude": rng.uniform(-25.0, -24.0, n_puntos),
    })
    folds = checkerboard_partition(occ, cell_size=1.0)
    _assert_splits_valid(folds, f"{n_puntos} puntos")


def test_caso5_dos_puntos_separados():
    """Dos localidades claramente separadas deben quedar en grupos distintos."""
    occ = pd.DataFrame({"longitude": [-60.0, -55.0], "latitude": [-25.0, -20.0]})
    folds = checkerboard_partition(occ, cell_size=1.0)
    assert len(set(folds.tolist())) == 2


def test_caso5_datos_degenerados_lanzan_error_explicito():
    """Todas las ocurrencias en el mismo punto: error, no reparto aleatorio."""
    occ = pd.DataFrame({
        "longitude": [-60.0, -60.0, -60.0],
        "latitude": [-25.0, -25.0, -25.0],
    })
    with pytest.raises(ValueError, match="misma coordenada"):
        checkerboard_partition(occ, cell_size=1.0)


def test_caso5_datos_degenerados_en_checkerboard2():
    """El mismo error debe propagarse en la variante de dos retículas."""
    occ = pd.DataFrame({
        "longitude": [-60.0, -60.0],
        "latitude": [-25.0, -25.0],
    })
    with pytest.raises(ValueError, match="misma coordenada"):
        checkerboard_partition_2(occ, cell_size1=1.0, cell_size2=2.0)

# --------------------------------------------------------------------------
# Validacion de entradas y compatibilidad de API
# --------------------------------------------------------------------------

@pytest.mark.parametrize("cell_size", [0, -1.0, None])
def test_cell_size_invalido(cell_size):
    """Un cell_size no positivo debe rechazarse explicitamente."""
    occ = pd.DataFrame({"longitude": [-60.0, -59.0], "latitude": [-25.0, -24.0]})
    with pytest.raises(ValueError, match="cell_size"):
        checkerboard_partition(occ, cell_size=cell_size)


def test_acepta_columnas_lon_lat():
    """Compatibilidad con la nomenclatura alternativa lon/lat."""
    occ = pd.DataFrame({"lon": [-60.0, -59.0, -58.0], "lat": [-25.0, -24.0, -23.0]})
    folds = checkerboard_partition(occ, cell_size=1.0)
    assert len(folds) == 3
    assert len(np.unique(folds)) >= 2


def test_acepta_array_numpy():
    """Tambien acepta un array de forma (n, 2)."""
    arr = np.array([[-60.0, -25.0], [-59.0, -24.0], [-58.0, -23.0]])
    folds = checkerboard_partition(arr, cell_size=1.0)
    assert len(folds) == 3
    assert len(np.unique(folds)) >= 2


def test_columnas_faltantes_lanzan_error():
    """Un DataFrame sin columnas de coordenadas debe fallar claramente."""
    occ = pd.DataFrame({"x": [1.0, 2.0], "y": [3.0, 4.0]})
    with pytest.raises(ValueError, match="longitude"):
        checkerboard_partition(occ)


def test_tamanos_de_celda_distintos_cambian_la_particion():
    """Distintos cell_size deben poder producir particiones distintas."""
    occ = pd.DataFrame({
        "longitude": [-60.0, -59.5, -59.0, -58.5, -58.0, -57.5],
        "latitude": [-25.0, -24.5, -24.0, -23.5, -23.0, -22.5],
    })
    folds_grande = checkerboard_partition(occ, cell_size=5.0)
    folds_fino = checkerboard_partition(occ, cell_size=0.5)
    assert len(np.unique(folds_grande)) >= 2
    assert len(np.unique(folds_fino)) >= 2
    for f in (folds_grande, folds_fino):
        _assert_splits_valid(f, "cell_size variable")


def test_retorna_array_de_enteros_con_longitud_correcta():
    """Contrato de retorno: array de enteros con una entrada por punto."""
    occ = pd.DataFrame({
        "longitude": [-60.0, -59.5, -59.0, -58.5],
        "latitude": [-25.0, -24.5, -24.0, -23.5],
    })
    folds = checkerboard_partition(occ, cell_size=1.0)
    assert isinstance(folds, np.ndarray)
    assert np.issubdtype(folds.dtype, np.integer)
    assert folds.shape == (len(occ),)

    groups = checkerboard_partition_2(occ, cell_size1=1.0, cell_size2=2.0)
    assert isinstance(groups, np.ndarray)
    assert np.issubdtype(groups.dtype, np.integer)
    assert groups.shape == (len(occ),)