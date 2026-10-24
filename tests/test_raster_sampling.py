"""
Tests focalizados para P1-9 (nodata) y P1-10 (CRS) en ``raster_sampling``.

Contexto de los defectos corregidos
-----------------------------------
P1-9: ``sample_raster`` muestreaba con ``src.sample(coords)`` SIN mascara, de
modo que una celda declarada ``nodata`` entraba al modelo como si fuera un
valor ambiental valido (tipicamente ``0.0`` o el propio valor centinela). Un
background sobre nodata se convertia ademas en un "valor bajo" ficticio que
ensuciaba el espacio de variables.

P1-10: el modulo nunca abria el raster para leer su CRS ni comparaba el CRS de
las coordenadas con el del raster. Coordenadas expresadas en un sistema distinto
se interpretaban en el CRS del raster y devolvian valores silenciosamente
falsos, sin ningun error ni advertencia.

Contrato actual
---------------
* Devuelve una matriz ``(n_puntos, n_rasters)`` de valores **validos**.
* Falla con ``ValueError`` si algun punto cae en ``nodata``, no finito, o
  fuera de la extension.
* Las coordenadas se interpretan en EPSG:4326; si el raster declara otro CRS
  se transforman explicitamente; si no declara CRS, falla.
"""

import numpy as np
import pytest
import rasterio
from rasterio.transform import from_origin

from pyenmeval.raster_sampling import sample_raster


# --------------------------------------------------------------------------
# Utilidades: rasters sinteticos
# --------------------------------------------------------------------------

def _crear_raster(directorio, nombre, data, nodata=None, crs="EPSG:4326",
                  transform=None, driver="GTiff"):
    """Escribe un raster sintetico de una banda."""
    if transform is None:
        transform = from_origin(-60.0, -23.0, 0.1, 0.1)
    perfil = dict(
        driver=driver, height=data.shape[0], width=data.shape[1],
        count=1, dtype="float32", transform=transform,
    )
    if crs is not None:
        perfil["crs"] = crs
    if nodata is not None:
        perfil["nodata"] = nodata

    path = str(directorio / nombre)
    with rasterio.open(path, "w", **perfil) as dst:
        dst.write(data.astype("float32"), 1)
    return path


@pytest.fixture
def raster_valido(tmp_path):
    """Raster sin nodata: 10x10, valores constantes 25 salvo [0,0]=1."""
    data = np.full((10, 10), 25.0, dtype="float32")
    data[0, 0] = 1.0
    _crear_raster(tmp_path, "valido.tif", data)
    return tmp_path


# Centro de la celda (fila, col) del raster 10x10 con origen (-60,-23) paso 0.1
def _centro(fila, col):
    return (-60.0 + (col + 0.5) * 0.1, -23.0 - (fila + 0.5) * 0.1)


# ==========================================================================
# NODATA
# ==========================================================================

def test_nodata_1_raster_sin_nodata_devuelve_valores(raster_valido):
    """Sin nodata, la extraccion funciona con normalidad."""
    coords = [_centro(0, 0), _centro(1, 1)]
    valores = sample_raster(str(raster_valido), coords)
    assert valores.shape == (2, 1)
    assert np.isfinite(valores).all()
    assert valores[0, 0] == pytest.approx(1.0)
    assert valores[1, 0] == pytest.approx(25.0)


def test_nodata_2_coordenada_valida_devuelve_valor_correcto(raster_valido):
    """Una celda valida devuelve su valor exacto."""
    valores = sample_raster(str(raster_valido), [_centro(0, 0)])
    assert valores[0, 0] == pytest.approx(1.0)


def test_nodata_3_nodata_declarado_lanza_error(tmp_path):
    """Una celda nodata debe fallar, no devolver 0 ni el centinela."""
    data = np.full((10, 10), 25.0, dtype="float32")
    data[0, 1] = -9999.0
    _crear_raster(tmp_path, "con_nodata.tif", data, nodata=-9999.0)

    with pytest.raises(ValueError, match="nodata"):
        sample_raster(str(tmp_path), [_centro(0, 1)])


def test_nodata_4_nodata_con_nan_lanza_error(tmp_path):
    """Un nodata representado como NaN tambien debe detectarse."""
    data = np.full((10, 10), 25.0, dtype="float32")
    data[0, 1] = np.nan
    _crear_raster(tmp_path, "nan.tif", data, nodata=np.nan)

    with pytest.raises(ValueError, match="nodata"):
        sample_raster(str(tmp_path), [_centro(0, 1)])


def test_nodata_5_nunca_devuelve_cero_silencioso(tmp_path):
    """El sintoma original era un 0.0 silencioso; no debe ocurrir."""
    data = np.full((10, 10), 25.0, dtype="float32")
    data[0, 1] = 0.0
    _crear_raster(tmp_path, "con_cero.tif", data)

    # Un 0.0 DECLARADO como valor valido si es legitimo...
    valores = sample_raster(str(tmp_path), [_centro(0, 1)])
    assert valores[0, 0] == pytest.approx(0.0)

    # ...pero si ademas hay nodata en otra celda, debe fallar y no devolver 0.
    data2 = data.copy()
    data2[0, 2] = np.nan
    _crear_raster(tmp_path, "con_cero2.tif", data2, nodata=np.nan)
    with pytest.raises(ValueError, match="nodata"):
        sample_raster(str(tmp_path), [_centro(0, 2)])


def test_nodata_6_valores_negativos_validos_no_confundidos(tmp_path):
    """Un valor negativo legitimo no es nodata si el raster no lo declara."""
    data = np.full((10, 10), 25.0, dtype="float32")
    data[0, 0] = -45.5
    _crear_raster(tmp_path, "negativo.tif", data, nodata=-9999.0)

    valores = sample_raster(str(tmp_path), [_centro(0, 0)])
    assert valores[0, 0] == pytest.approx(-45.5)


def test_nodata_7_fuera_de_extension_lanza_error(raster_valido):
    """Una coordenada fuera del extent debe fallar, no devolver 0."""
    with pytest.raises(ValueError, match="fuera de la ext"):
        sample_raster(str(raster_valido), [(10.0, -20.0)])


def test_nodata_8_fuera_por_limite_inferior(raster_valido):
    """Tambien se detecta la caida por debajo del borde sur."""
    with pytest.raises(ValueError, match="fuera de la ext"):
        sample_raster(str(raster_valido), [(-59.95, -30.0)])


def test_nodata_9_una_sola_capa_nodata_entre_varias_falla(tmp_path):
    """Si una de varias capas tiene nodata en un punto, se detecta."""
    data_ok = np.full((10, 10), 25.0, dtype="float32")
    _crear_raster(tmp_path, "a.tif", data_ok)

    data_bad = data_ok.copy()
    data_bad[0, 0] = np.nan
    _crear_raster(tmp_path, "b.tif", data_bad, nodata=np.nan)

    # Ambas capas son validas en otra celda.
    assert sample_raster(str(tmp_path), [_centro(1, 1)]).shape == (1, 2)

    # Pero en la celda (0,0) la segunda capa es nodata -> debe fallar.
    with pytest.raises(ValueError, match="nodata"):
        sample_raster(str(tmp_path), [_centro(0, 0)])

# ==========================================================================
# CRS
# ==========================================================================

def test_crs_1_mismo_crs_funciona(raster_valido):
    """Escenario A: raster y coordenadas en EPSG:4326."""
    coords = [_centro(0, 0), _centro(1, 1), _centro(2, 2)]
    valores = sample_raster(str(raster_valido), coords)
    assert valores.shape == (3, 1)
    assert valores[0, 0] == pytest.approx(1.0)
    assert valores[1, 0] == pytest.approx(25.0)


def test_crs_2_raster_utm_transforma_desde_lonlat(tmp_path):
    """Escenario B: raster EPSG:32721, coordenadas en lon/lat -> transforma."""
    from pyproj import Transformer

    transform = from_origin(100000, 7800000, 80000, 600000)
    data = np.arange(100).reshape(10, 10).astype("float32")
    ruta = _crear_raster(
        tmp_path, "utm.tif", data, crs="EPSG:32721", transform=transform
    )

    # Punto UTM arbitrario dentro de la-extension del raster.
    x_utm = 100000 + 2.5 * 80000
    y_utm = 7800000 - 3.5 * 60000

    # La fila/col esperadas se obtienen del propio raster, no se fijan a mano.
    with rasterio.open(ruta) as src:
        fila, col = src.index(x_utm, y_utm)
        esperado = float(data[fila, col])

    inversa = Transformer.from_crs("EPSG:32721", "EPSG:4326", always_xy=True)
    lon, lat = inversa.transform(x_utm, y_utm)

    valores = sample_raster(str(tmp_path), [(lon, lat)])

    assert valores.shape == (1, 1)
    assert valores[0, 0] == pytest.approx(esperado), (
        f"La transformacion CRS no situo el punto en la celda esperada "
        f"(fila={fila}, col={col})."
    )


def test_crs_3_raster_sin_crs_falla_explicitamente(tmp_path):
    """Un raster sin CRS no debe asumirse: falla con mensaje explicito."""
    data = np.full((10, 10), 25.0, dtype="float32")
    _crear_raster(tmp_path, "sin_crs.tif", data, crs=None)

    with pytest.raises(ValueError, match="no declara CRS"):
        sample_raster(str(tmp_path), [_centro(0, 0)])


def test_crs_4_requiere_crs_false_permite_diagnostico(tmp_path):
    """require_crs=False omite la comprobacion (uso de diagnostico)."""
    data = np.full((10, 10), 25.0, dtype="float32")
    _crear_raster(tmp_path, "sin_crs2.tif", data, crs=None)

    valores = sample_raster(str(tmp_path), [_centro(0, 0)], require_crs=False)
    assert valores[0, 0] == pytest.approx(25.0)


def test_crs_5_fuera_de_cobertura_tras_transformar(tmp_path):
    """Un punto que al transformar cae fuera del extent tambien falla."""
    transform = from_origin(100000, 7800000, 80000, 600000)
    data = np.full((10, 10), 25.0, dtype="float32")
    _crear_raster(tmp_path, "utm2.tif", data, crs="EPSG:32721", transform=transform)

    # lon/lat muy lejos: tras transformar queda fuera del extent UTM.
    with pytest.raises(ValueError, match="fuera de la ext"):
        sample_raster(str(tmp_path), [(-80.0, -40.0)])


# ==========================================================================
# ESTRUCTURA Y FORMATO
# ==========================================================================

def test_formato_1_admite_asc(tmp_path):
    """Los rasters .asc siguen soportados (formato original del pipeline)."""
    data = np.full((10, 10), 25.0, dtype="float32")
    _crear_raster(tmp_path, "a.asc", data, driver="AAIGrid")

    valores = sample_raster(str(tmp_path), [_centro(1, 1)])
    assert valores[0, 0] == pytest.approx(25.0)


def test_formato_2_admite_tif(tmp_path):
    """Tambien .tif, que antes se ignoraba silenciosamente."""
    data = np.full((10, 10), 25.0, dtype="float32")
    _crear_raster(tmp_path, "a.tif", data)

    valores = sample_raster(str(tmp_path), [_centro(1, 1)])
    assert valores[0, 0] == pytest.approx(25.0)


def test_formato_3_multiples_rasters_ordenados(tmp_path):
    """Cada archivo aporta una columna, en orden alfabetico."""
    data = np.full((10, 10), 25.0, dtype="float32")
    _crear_raster(tmp_path, "b_segundo.tif", data + 1)
    _crear_raster(tmp_path, "a_primero.tif", data)

    valores = sample_raster(str(tmp_path), [_centro(1, 1)])
    assert valores.shape == (1, 2)
    assert valores[0, 0] == pytest.approx(25.0)
    assert valores[0, 1] == pytest.approx(26.0)


def test_formato_4_ignora_archivos_no_raster(tmp_path):
    """Archivos ajenos (.prj, .txt) no se toman como capas."""
    data = np.full((10, 10), 25.0, dtype="float32")
    _crear_raster(tmp_path, "a.tif", data)
    (tmp_path / "notas.txt").write_text("no es un raster")
    (tmp_path / "b.csv").write_text("1,2,3")

    valores = sample_raster(str(tmp_path), [_centro(1, 1)])
    assert valores.shape == (1, 1)


def test_formato_5_directorio_vacio_falla(tmp_path):
    """Un directorio sin rasters debe fallar con mensaje claro."""
    with pytest.raises(FileNotFoundError, match="No se encontraron rasters"):
        sample_raster(str(tmp_path), [_centro(0, 0)])


def test_formato_6_directorio_inexistente_falla(tmp_path):
    """Un directorio inexistente debe fallar."""
    with pytest.raises(FileNotFoundError, match="no existe"):
        sample_raster(str(tmp_path / "no_existe"), [_centro(0, 0)])


def test_formato_7_coordenadas_vacias_devuelve_matriz_vacia(raster_valido):
    """Sin coordenadas se devuelve una matriz vacia sin error."""
    valores = sample_raster(str(raster_valido), [])
    assert valores.shape[0] == 0


def test_formato_8_tipo_y_forma_de_retorno(raster_valido):
    """El retorno es float64 con forma (n_puntos, n_rasters)."""
    coords = [_centro(0, 0), _centro(1, 1), _centro(2, 2)]
    valores = sample_raster(str(raster_valido), coords)

    assert isinstance(valores, np.ndarray)
    assert valores.dtype == np.float64
    assert valores.shape == (3, 1)


# ==========================================================================
# INTEGRACION CON MaxNet
# ==========================================================================

def test_integracion_1_maxnet_recibe_matriz_limpia(raster_valido):
    """Las matrices que llegan a MaxNet no contienen nodata ni NaN."""
    from pyenmeval.maxnet_model import MaxNetModel

    rng = np.random.default_rng(0)
    n_pres, n_bg = 200, 400
    coords_pres = [_centro(rng.integers(0, 10), rng.integers(0, 10))
                   for _ in range(n_pres)]
    coords_bg = [_centro(rng.integers(0, 10), rng.integers(0, 10))
                 for _ in range(n_bg)]

    X_pres = sample_raster(str(raster_valido), coords_pres)
    X_bg = sample_raster(str(raster_valido), coords_bg)

    assert np.isfinite(X_pres).all()
    assert np.isfinite(X_bg).all()
    assert not (X_pres == -9999).any()

    X = np.vstack([X_pres, X_bg])
    y = np.r_[np.ones(n_pres), np.zeros(n_bg)]
    assert X.shape[0] == y.shape[0], "X e y deben estar alineados"

    model = MaxNetModel("L", 1.0)
    model.fit(X, y)
    assert model._build_features(X).shape[0] == len(y)


def test_integracion_2_nodata_impide_llegar_al_modelo(tmp_path):
    """Un raster con nodata corta el pipeline ANTES de entrenar."""
    from pyenmeval.maxnet_model import MaxNetModel

    data = np.full((10, 10), 25.0, dtype="float32")
    data[3, 3] = np.nan
    _crear_raster(tmp_path, "con_nodata.tif", data, nodata=np.nan)

    coords = [_centro(3, 3)]  # cae en la celda nodata
    with pytest.raises(ValueError, match="nodata"):
        sample_raster(str(tmp_path), coords)

    # Ningun modelo se ha ajustado: la contaminacion es imposible.
    assert True


def test_integracion_3_datos_validos_no_cambian_comportamiento(tmp_path):
    """Un dataset completamente valido se muestrea sin infracciones."""
    data = np.random.default_rng(7).uniform(5, 30, size=(10, 10))
    _crear_raster(tmp_path, "limpio.tif", data)

    coords = [_centro(f, c) for f in range(10) for c in range(10)]
    valores = sample_raster(str(tmp_path), coords)

    assert valores.shape == (100, 1)
    assert np.isfinite(valores).all()
    assert valores.min() >= 5.0 and valores.max() <= 30.0


def test_integracion_4_enmevaluate_recibe_coordenadas_4326(tmp_path):
    """ENMevaluate envia lon/lat, que es el CRS que sample_raster asume."""
    import inspect

    from pyenmeval import enmevaluate

    fuente = inspect.getsource(enmevaluate.ENMevaluate.run_kfold)
    assert 'to_crs("EPSG:4326")' in fuente, (
        "ENMevaluate debe entregar coordenadas en EPSG:4326."
    )