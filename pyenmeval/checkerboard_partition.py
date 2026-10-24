# pyenmeval/checkerboard_partition.py
#
# Particiones espaciales tipo checkerboard.
#
# Correspondencia con ENMeval (R):
#   checkerboard1 -> checkerboard_partition      (2 grupos)
#   checkerboard2 -> checkerboard_partition_2    (4 grupos)
#
# La retícula se construye de forma RELATIVA al extent de las ocurrencias
# (origen en el mínimo de lon/lat), no de forma absoluta sobre 0. Una
# retícula absoluta hace que el índice de celda herede la paridad del signo
# de la coordenada (las longitudes del hemisferio oeste son negativas) y,
# con mucha frecuencia, todos los puntos caen en celdas de la misma clase
# de paridad, dejando un único grupo.

import numpy as np


def _extract_xy(occ_df):
    """Extrae (longitude, latitude) como arrays numpy.

    Acepta tanto DataFrame con columnas 'longitude'/'latitude' como un array
    numpy de forma (n, 2).
    """
    if isinstance(occ_df, np.ndarray):
        arr = np.asarray(occ_df, dtype=float)
        if arr.ndim != 2 or arr.shape[1] < 2:
            raise ValueError(
                "El array de ocurrencias debe tener forma (n, 2) con "
                "[longitude, latitude]."
            )
        return arr[:, 0], arr[:, 1]

    for lon_col, lat_col in (("longitude", "latitude"), ("lon", "lat")):
        if lon_col in occ_df.columns and lat_col in occ_df.columns:
            return (
                np.asarray(occ_df[lon_col], dtype=float),
                np.asarray(occ_df[lat_col], dtype=float),
            )

    raise ValueError(
        "El DataFrame de ocurrencias debe contener las columnas "
        "'longitude'/'latitude' (o 'lon'/'lat')."
    )


def _two_spatial_groups(folds):
    """Indica si la asignación produce al menos dos grupos no vacíos."""
    return len(np.unique(folds)) >= 2


def _assign_by_median(values):
    """Parte el extent en dos mitades usando la mediana de `values`.

    Los puntos menores o iguales a la mediana van al grupo 0; el resto al
    grupo 1. Es una partición espacial contigua y determinista.
    """
    if len(np.unique(values)) < 2:
        return None
    folds = (values > np.median(values)).astype(int)
    return folds if _two_spatial_groups(folds) else None


def _build_checkerboard_folds(lon, lat, cell_size):
    """Construye la asignación checkerboard con degradación controlada.

    Estrategia en cascada, todas espacialmente válidas:

    1. Paridad de la retícula: ``(lon_idx + lat_idx) % 2``. Es el
       checkerboard canónico; la celda (i, j) es "negra" cuando i + j es
       impar, de modo que celdas contiguas reciben grupos distintos.
    2. Si la paridad colapsa a un único grupo (todos los puntos en celdas
       de la misma paridad), se divide el extent por la mediana del índice
       de celda combinado. Sigue siendo una separación espacial contigua.
    3. Si tampoco es posible, se divide por la mediana de la longitud o de
       la latitud, separando el extent en dos mitades contiguas.

    Devuelve ``(folds, strategy)`` donde ``folds`` es None cuando los datos
    son genuinamente degenerados (todos los puntos en el mismo lugar).
    """
    lon_min, lat_min = float(lon.min()), float(lat.min())

    lon_idx = np.floor((lon - lon_min) / cell_size).astype(int)
    lat_idx = np.floor((lat - lat_min) / cell_size).astype(int)

    # 1. Paridad de la retícula (comportamiento canónico del checkerboard).
    folds = ((lon_idx + lat_idx) % 2).astype(int)
    if _two_spatial_groups(folds):
        return folds, "parity"

    # 2. Mediana del índice de celda combinado.
    folds = _assign_by_median(lon_idx + lat_idx)
    if folds is not None:
        return folds, "median-cell-index"

    # 3. Mediana de la coordenada que más varíe.
    if (lon.max() - lon.min()) >= (lat.max() - lat.min()):
        candidates = ((lon, "median-longitude"), (lat, "median-latitude"))
    else:
        candidates = ((lat, "median-latitude"), (lon, "median-longitude"))

    for values, strategy in candidates:
        folds = _assign_by_median(values)
        if folds is not None:
            return folds, strategy

    return None, "degenerate"


def checkerboard_partition(occ_df, cell_size=1.0):
    """
    Genera particiones espaciales tipo checkerboard (2 grupos).

    Parameters
    ----------
    occ_df : DataFrame o numpy.ndarray
        Columnas longitude y latitude (o 'lon'/'lat'), o array de forma
        (n, 2) con [longitude, latitude].
    cell_size : float, opcional
        Tamaño de celda de la grícula, en las unidades del CRS.

    Returns
    -------
    numpy.ndarray
        Vector con el fold asignado a cada punto.

    Raises
    ------
    ValueError
        Si `cell_size` no es positivo, si no hay ocurrencias, o si todas las
        ocurrencias coinciden en la misma coordenada (en ese caso no existe
        ninguna partición espacial posible).
    """
    lon, lat = _extract_xy(occ_df)

    if cell_size is None or cell_size <= 0:
        raise ValueError(f"cell_size debe ser positivo, recibido: {cell_size!r}")

    if len(lon) == 0:
        raise ValueError("No hay ocurrencias para particionar.")

    folds, strategy = _build_checkerboard_folds(lon, lat, cell_size)

    if folds is None:
        raise ValueError(
            "No es posible construir una partición checkerboard: todas las "
            "ocurrencias comparten la misma coordenada. Se requieren al menos "
            "dos localidades distintas para particionar espacialmente."
        )

    return folds.astype(int)


def checkerboard_partition_2(occ_df, cell_size1=1.0, cell_size2=2.0):
    """
    Checkerboard con dos retículas anidadas -> hasta 4 grupos (2x2).

    Combina las dos particiones checkerboard como dimensiones independientes.
    La codificación es ``2 * g1 + g2``, donde ``g1`` y ``g2`` son los grupos
    (0/1) de cada retícula. Así las cuatro combinaciones posibles

        (g1, g2) = (0,0), (0,1), (1,0), (1,1)

    reciben identificadores distintos (0, 1, 2, 3) y conservan su
    localización espacial: cada grupo es la intersección de una clase del
    primer checkerboard con una clase del segundo.

    Parameters
    ----------
    occ_df : DataFrame o numpy.ndarray
        Columnas longitude y latitude (o 'lon'/'lat'), o array de forma
        (n, 2) con [longitude, latitude].
    cell_size1, cell_size2 : float, opcional
        Tamaños de celda de cada retícula. Deben ser distintos: dos retículas
        idénticas no aportarían información espacial.

    Returns
    -------
    numpy.ndarray
        Vector con el grupo 0-3 asignado a cada punto.

    Raises
    ------
    ValueError
        Si `cell_size1` es igual a `cell_size2`, o si los datos son
        degenerados.
    """
    if cell_size1 == cell_size2:
        raise ValueError(
            "cell_size1 y cell_size2 deben ser distintos: dos retículas "
            f"idénticas no aportan información espacial. Recibido {cell_size1!r}."
        )

    folds1 = checkerboard_partition(occ_df, cell_size=cell_size1)
    folds2 = checkerboard_partition(occ_df, cell_size=cell_size2)

    # Codificación de dos dimensiones: NO usar (f1 + f2) % 2, porque esa
    # expresión colapsa (0,1) y (1,0) en el mismo grupo y reduce las cuatro
    # combinaciones espaciales a solo dos.
    return (2 * folds1 + folds2).astype(int)