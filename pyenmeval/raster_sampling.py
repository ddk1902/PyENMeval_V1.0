import os

import numpy as np
import rasterio

# Extensiones de raster admitidas por el pipeline (MaxNet/ENMeval leen ASCII grid).
RASTER_EXTENSIONS = (".asc", ".tif", ".tiff")


def _list_rasters(raster_dir):
    """Lista los rasters del directorio, ordenados de forma determinista."""
    if not os.path.isdir(raster_dir):
        raise FileNotFoundError(
            f"El directorio de predictores no existe: {raster_dir}"
        )

    files = sorted(
        f for f in os.listdir(raster_dir)
        if f.lower().endswith(RASTER_EXTENSIONS)
    )

    if not files:
        raise FileNotFoundError(
            f"No se encontraron rasters en {raster_dir}. "
            f"Extensiones admitidas: {', '.join(RASTER_EXTENSIONS)}"
        )

    return files


def _sample_one(src, coords, path):
    """Extrae los valores de una capa, distinguiendo nodata y fuera de extent.

    rasterio no marca como invalidos los puntos fuera de la extension cuando se
    usa ``sample`` sin mascara, y devuelve ``0`` como si fuera un valor real.
    Por eso se comprueba explicitamente el extent antes de muestrear.
    """
    nodata = src.nodata

    coords = [(float(x), float(y)) for x, y in coords]
    dentro = [
        (src.bounds.left <= x <= src.bounds.right)
        and (src.bounds.bottom <= y <= src.bounds.top)
        for x, y in coords
    ]

    fuera = [i for i, ok in enumerate(dentro) if not ok]
    if fuera:
        raise ValueError(
            f"{len(fuera)} coordenada(s) caen fuera de la extensión del raster "
            f"{path} (x0={src.bounds.left}, y0={src.bounds.bottom}, "
            f"x1={src.bounds.right}, y1={src.bounds.top}). "
            "No se puede asignar un valor ambiental fiable. "
            "Filtre las ocurrencias y el background al area del raster."
        )

    # masked=True hace que nodata llegue como MaskedArray en vez de como valor.
    muestras = src.sample(coords, masked=True)

    valores = []
    invalidos = []
    for i, muestra in enumerate(muestras):
        if np.ma.is_masked(muestra):
            invalidos.append((i, nodata))
            valores.append(np.nan)
            continue
        valor = float(muestra[0])
        if not np.isfinite(valor):
            invalidos.append((i, "no finito"))
            valores.append(np.nan)
            continue
        valores.append(valor)

    if invalidos:
        detalle = ", ".join(
            f"indice {i} (nodata={nd})" for i, nd in invalidos[:10]
        )
        if len(invalidos) > 10:
            detalle += f", y {len(invalidos) - 10} mas"
        raise ValueError(
            f"{len(invalidos)} coordenada(s) del raster {path} tienen valor "
            f"nodata o no finito: {detalle}. "
            "Un nodata no puede convertirse en un valor ambiental (0.0), "
            "porque sesgaria el modelo. Recorte el area de estudio para "
            "excluir las celdas nodata, o reemplacelas por un valor valido."
        )

    return valores


def _sample_transformed(src, coords, path, coords_crs):
    """Transforma las coordenadas al CRS del raster y las muestrea."""
    from pyproj import Transformer

    transformer = Transformer.from_crs(coords_crs, src.crs, always_xy=True)
    xs, ys = transformer.transform(
        [x for x, _ in coords], [y for _, y in coords]
    )
    transformados = list(zip(xs, ys))

    # Tras transformar puede quedar fuera del extent (p. ej. al cruzar el
    # meridiano o un limite de zona UTM). _sample_one lo detecta.
    return _sample_one(src, transformados, path)


def sample_raster(raster_dir, coords, require_crs=True):
    """Extrae valores ambientales para un conjunto de coordenadas.

    Contrato
    --------
    Devuelve una matriz ``(n_puntos, n_rasters)`` de valores **validos**.

    * Si alguna coordenada cae sobre ``nodata``, la funcion **falla con
      ``ValueError``**. No devuelve 0 ni NaN, porque ambos contaminarian el
      modelo sin avisar.
    * Si alguna coordenada queda fuera de la extension del raster, tambien
      falla con ``ValueError``.
    * Las coordenadas se interpretan en ``EPSG:4326`` (lon/lat). Si un raster
      declara otro CRS, se transforman de forma explicita con pyproj. Si el
      raster no declara CRS, se falla en lugar de asumirlo.

    Parameters
    ----------
    raster_dir : str
        Directorio con los rasters ambientales.
    coords : sequence of (x, y)
        Coordenadas de los puntos a muestrear, en lon/lat (EPSG:4326).
    require_crs : bool, opcional
        Si es ``False`` se omite la comprobacion y la transformacion de CRS.
        Por defecto ``True``. Usar ``False`` solo para diagnostico.

    Returns
    -------
    numpy.ndarray
        Matriz de forma ``(len(coords), n_rasters)`` en dtype float64.
    """
    coords = [(float(x), float(y)) for x, y in coords]
    if not coords:
        return np.empty((0, 0), dtype=float)

    files = _list_rasters(raster_dir)

    # ENMevaluate envia lon/lat en EPSG:4326 (ver .to_crs("EPSG:4326") en
    # enmevaluate.run_kfold), por lo que ese es el CRS de entrada del contrato.
    coords_crs = "EPSG:4326"

    columnas = []
    for f in files:
        path = os.path.join(raster_dir, f)
        with rasterio.open(path) as src:
            raster_crs = src.crs

            if require_crs:
                if raster_crs is None:
                    raise ValueError(
                        f"El raster {path} no declara CRS. No es posible "
                        "verificar la coherencia espacial con las coordenadas. "
                        "Defina el CRS del raster, o use require_crs=False "
                        "solo para diagnostico."
                    )
                if raster_crs.to_string() != coords_crs:
                    columnas.append(
                        _sample_transformed(src, coords, path, coords_crs)
                    )
                    continue

            columnas.append(_sample_one(src, coords, path))

    return np.column_stack(columnas).astype(float)