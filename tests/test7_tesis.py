# run_all.py
"""
Pipeline completo para replicar el flujo de la tesis ENMeval (Python).
- Lee ocurrencias balanceadas (CSV)
- Extrae variables ambientales (lista de rasters)
- Genera background
- Selecciona método de partición según n presencias
- Ejecuta ENMevaluate por especie x año
- Guarda predicciones .tif y objetos .pkl
- Calcula promedio por especie (usa utils.generar_mapa_promedio)
- Genera raster clasificado (semaforo) y PNG con leyenda
"""

import os
import sys
import glob
import math
import pickle
import warnings
from pathlib import Path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
from rasterio.enums import Resampling
from rasterio.plot import show
import matplotlib.pyplot as plt

# Importa tu librería y util (asegúrate que pyenmeval esté en PYTHONPATH)
from pyenmeval.enmevaluate import ENMevaluate, extract_raster_values, generate_background
# Importa la utilidad externa que pediste mantener fuera del script:
from utils.utils_rasters import generar_mapa_promedio

# ------- CONFIG ------
INPUT_CSV = r"C:/Users/gomez/Desktop/R_Inv01-528/salidas/tesis/1km/ocurrencias_balanceadas_thinned_1km.csv"
RASTER_FOLDER = r"C:/Users/gomez/Desktop/R_Inv01-528/rasters_GEE/medias_anuales"
SHAPE_DEPT = r"C:/Users/gomez/Desktop/R_Inv01-528/shapefiles/Departamentos_Paraguay_INE_2022.shp"
OUTPUT_DIR = r"C:/Users/gomez/Desktop/R_Inv01-528/resultados_finales_python"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# parámetros
N_BG = 5000
BUFFER_BG = 0.1
K_DEFAULT = 4
THIN_DISTANCE_M = None  # si quieres aplicar thinning en metros (None = desactivado)
SEED = 42

# ------- FUNCIONES AUX ----------
def ensure_shapefile_crs(shp_path, target_epsg=32721):
    """
    Lee shapefile y si no tiene CRS asignado lo fija a EPSG:32721 (UTM21S),
    luego devuelve la versión reproyectada a EPSG:4326 (WGS84).
    """
    g = gpd.read_file(shp_path)
    if g.crs is None:
        print(f"Shapefile {shp_path} sin CRS. Asignando EPSG:{target_epsg}.")
        g = g.set_crs(epsg=target_epsg)
    # obtener copia en WGS84 para superponer con rasters (GEE típicamente en WGS84)
    g_wgs84 = g.to_crs(epsg=4326)
    return g, g_wgs84

def make_block_labels(df):
    """
    Crea 4 bloques (NW, NE, SW, SE) usando lon/lat del DataFrame.
    Asume columns 'lon','lat' en WGS84.
    Devuelve array de etiquetas (len == len(df)).
    """
    x = df['lon'].values
    y = df['lat'].values
    xmin, xmax = x.min(), x.max()
    ymin, ymax = y.min(), y.max()
    xmid = (xmin + xmax) / 2.0
    ymid = (ymin + ymax) / 2.0
    labels = np.zeros(len(df), dtype=int)
    # NW (0), NE (1), SW (2), SE (3)
    labels[(x <= xmid) & (y >= ymid)] = 0
    labels[(x >  xmid) & (y >= ymid)] = 1
    labels[(x <= xmid) & (y <  ymid)] = 2
    labels[(x >  xmid) & (y <  ymid)] = 3
    return labels

def save_pickle(obj, path):
    with open(path, "wb") as f:
        pickle.dump(obj, f)

def read_rasters_list(folder):
    rasters = sorted(glob.glob(os.path.join(folder, "*.tif")))
    if len(rasters) == 0:
        raise FileNotFoundError(f"No rasters found in: {folder}")
    return rasters

def classify_and_save_semaforo(mean_tif_path, out_class_tif, out_png, n_classes=5):
    """
    Lee un raster promedio (float), calcula cortes por cuantiles y genera:
    - raster clasificado uint8 (0..n_classes, 0 = nodata)
    - PNG con leyenda semáforo (colores manuales)
    """
    with rasterio.open(mean_tif_path) as src:
        arr = src.read(1).astype('float32')
        meta = src.meta.copy()
        nodata = src.nodata
        if nodata is None:
            nodata = np.nan

    # convertir nodata a np.nan
    arr_masked = np.where((np.isclose(arr, nodata)) | np.isnan(arr), np.nan, arr)

    vals = arr_masked[~np.isnan(arr_masked)]
    if vals.size == 0:
        print(f"No valid values in {mean_tif_path} to classify.")
        return False

    probs = np.linspace(0, 1, n_classes + 1)
    cuts = np.quantile(vals, probs)
    # ensure strictly increasing: tiny jitter
    for i in range(1, len(cuts)):
        if cuts[i] <= cuts[i-1]:
            cuts[i] = cuts[i-1] + 1e-9

    # digitize into 1..n_classes
    classified = np.zeros_like(arr_masked, dtype=np.uint8)
    for i in range(n_classes):
        lower = cuts[i]
        upper = cuts[i+1]
        mask = (arr_masked >= lower) & (arr_masked <= upper)
        classified[mask] = i + 1
    classified[np.isnan(arr_masked)] = 0  # nodata as class 0

    # guardar tif clasificado
    meta_class = meta.copy()
    meta_class.update(dtype=rasterio.uint8, count=1, nodata=0)
    with rasterio.open(out_class_tif, "w", **meta_class) as dst:
        dst.write(classified, 1)

    # PNG con leyenda
    cmap = ['#63AB3E', '#6DBE45', '#FFFF66', '#FF9900', '#CC0000']  # 1..5
    cmap = cmap[:n_classes]

    plt.figure(figsize=(9, 9))
    ax = plt.gca()
    # mostrar como imagen (usar origin lower para latitudes correctas)
    show(classified, ax=ax, title=os.path.basename(out_png), cmap=plt.matplotlib.colors.ListedColormap(['white'] + cmap))
    # leyenda manual
    # etiquetas con cortes redondeados
    labels = []
    for i in range(n_classes):
        lower = cuts[i]
        upper = cuts[i+1]
        labels.append(f"{lower:.3f}–{upper:.3f}")
    # crear legend patches
    import matplotlib.patches as mpatches
    patches = [mpatches.Patch(color=cmap[i], label=f"{labels[i]}") for i in range(n_classes)]
    ax.legend(handles=patches, title="Nivel de probabilidad (promedio)", loc='lower left', frameon=True)
    plt.axis('off')
    plt.savefig(out_png, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✅ Semaforo PNG guardado: {out_png}")
    return True

# ------- MAIN -------
def main():
    print("=== RUN ALL: Inicio pipeline ===")

    # 0) listar rasters
    raster_files = read_rasters_list(RASTER_FOLDER)
    print(f"Rasters detectados: {len(raster_files)} archivos")

    # 1) leer ocurrencias (ya balanceadas)
    occs = pd.read_csv(INPUT_CSV)
    # normalizar nombres a minúsculas si vienen en mayúsculas (especialmente 'region')
    if 'region' in occs.columns:
        occs['region'] = occs['region'].astype(str).str.strip().str.lower()

    # asegurar lon/lat
    if 'lon' not in occs.columns or 'lat' not in occs.columns:
        # intentar detectar nombres comunes
        mapping = {}
        for c in occs.columns:
            if c.lower() in ('longitude','long','decimallongitude'):
                mapping[c] = 'lon'
            if c.lower() in ('latitude','lat','decimallatitude'):
                mapping[c] = 'lat'
        occs = occs.rename(columns=mapping)
    if 'lon' not in occs.columns or 'lat' not in occs.columns:
        raise ValueError("CSV must contain 'lon' and 'lat' columns.")

    # 2) shapefile: asignar CRS si es necesario y cargar WGS84 para plotting
    shp_orig, shp_wgs84 = ensure_shapefile_crs(SHAPE_DEPT, target_epsg=32721)
    print("Shapefile cargado y reproyectado a WGS84 para mapas.")

    # 3) species x year loop (filtrar si hay columna species/year)
    # permitir casos donde CSV no tenga species/year -> lanzar error claro
    if 'species' not in occs.columns or 'year' not in occs.columns:
        raise ValueError("Input CSV must contain columns 'species' and 'year' (lowercase).")

    species_list = np.unique(occs['species'])
    years = np.unique(occs['year'])
    print(f"Especies detectadas: {species_list}")
    print(f"Años detectados: {years}")

    # directorios de salida
    pred_dir = os.path.join(OUTPUT_DIR, "predictions")
    eval_dir = os.path.join(OUTPUT_DIR, "enmeval_objects")
    os.makedirs(pred_dir, exist_ok=True)
    os.makedirs(eval_dir, exist_ok=True)

    # loop principal
    for sp in species_list:
        for yr in years:
            df_sub = occs[(occs['species'] == sp) & (occs['year'] == yr)].copy().reset_index(drop=True)
            n_orig = len(df_sub)
            if n_orig < 5:
                print(f"Muy pocos puntos para {sp} {yr} ({n_orig}), se omite.")
                continue
            print(f"\nProcesando {sp} {yr}: {n_orig} ocurrencias")

            # thinning opcional (ya dijiste que dataset viene balanceado; por eso omitimos salvo que THIN_DISTANCE_M set)
            if THIN_DISTANCE_M:
                df_thin = df_sub.copy()
                df_thin = df_thin.assign(lon=df_thin['lon'].astype(float), lat=df_thin['lat'].astype(float))
                df_thinned = ENMevaluate(pd.DataFrame({'lon':[],'lat':[]}), env_values=np.zeros((1,1)), bg_df=np.zeros((1,1))).occ_df  # dummy fallback (no-op)
                try:
                    df_thinned = df_sub  # si prefieres usar thin_points importalo o usa ENMevaluate.thin
                except Exception:
                    df_thinned = df_sub
            else:
                df_thinned = df_sub

            n_pres = len(df_thinned)
            # seleccionar metodo
            if n_pres >= 20:
                method = 'block'
            elif n_pres >= 10:
                method = 'kfold'
            else:
                method = 'jackknife'
            print(f"Método seleccionado: {method} (n={n_pres})")

            # generar background points (en lon/lat)
            bg_pts = generate_background(presences=df_thinned.rename(columns={'lon':'lon','lat':'lat'}),
                                         n=N_BG, seed=SEED, buffer=BUFFER_BG, x_col='lon', y_col='lat')
            # extraer variables ambientales: pres y bg
            try:
                env_pres = extract_raster_values(df_thinned[['lon','lat']].rename(columns={'lon':'lon','lat':'lat'}), raster_files)
            except Exception as e:
                print(f"Error extrayendo env_values para presencias {sp} {yr}: {e}")
                continue
            try:
                env_bg = extract_raster_values(bg_pts, raster_files)
            except Exception as e:
                print(f"Error extrayendo env_values para background {sp} {yr}: {e}")
                continue

            # construir ENMevaluate
            enm = ENMevaluate(
                occ_df=df_thinned[['lon','lat','species','year']] if {'species','year'}.issubset(df_thinned.columns)
                          else df_thinned[['lon','lat']],
                env_values=env_pres,
                bg_df=env_bg,
                k=K_DEFAULT,
                partition_method=method,
                thin_distance=None,
                balance_region_col=None,
                seed=SEED
            )

            # si block: crear etiquetas de bloque
            block_labels = None
            if method == 'block':
                block_labels = make_block_labels(df_thinned)
                # sanity: require at least 2 blocks with presences
                if len(np.unique(block_labels)) < 2:
                    print("No hay suficientes bloques distintos. Cambiando a kfold.")
                    method = 'kfold'

            # ejecutar
            try:
                if method == 'block':
                    res = enm.run_block(block_labels)
                elif method == 'kfold':
                    res = enm.run_kfold()
                else:
                    res = enm.run_jackknife()
            except Exception as e:
                print(f"Error en evaluación {sp} {yr}: {e}")
                continue

            # guardar resultados (metrics)
            metrics_path = os.path.join(pred_dir, f"{sp.replace(' ','_')}_{yr}_metrics.csv")
            try:
                if enm.results is not None:
                    enm.results.to_csv(metrics_path, index=False)
                    print(f"Métricas guardadas: {metrics_path}")
            except Exception as e:
                print("No se pudieron guardar métricas:", e)

            # guardar objeto enmeval (pickle)
            pkl_path = os.path.join(eval_dir, f"{sp.replace(' ','_')}_{yr}_enmeval.pkl")
            try:
                save_pickle(enm, pkl_path)
                print(f"ENMevaluate object saved: {pkl_path}")
            except Exception as e:
                print("No se pudo guardar objeto ENMevaluate:", e)

            # predecir a raster si modelo válido
            out_tif = os.path.join(pred_dir, f"{sp.replace(' ','_')}_{yr}_prediction.tif")
            try:
                if hasattr(enm, 'model') and enm.model is not None:
                    enm.predict_to_raster(raster_files, out_tif)
                else:
                    print(f" No se generó modelo válido para {sp} {yr}")
            except Exception as e:
                print(f" Error al predecir raster para {sp} {yr}: {e}")

    # FIN loop species-year
    print("\n Generando mapas promedio por especie (semaforo)...")
    # agrupar por especie: buscar todos los tifs generados
    pred_files = sorted(glob.glob(os.path.join(pred_dir, "*_prediction.tif")))
    species_from_preds = sorted(set([Path(p).name.split("_")[0] for p in pred_files]))
    for sp in species_from_preds:
        sp_tifs = [p for p in pred_files if Path(p).name.startswith(sp + "_")]
        if len(sp_tifs) == 0:
            continue
        mean_out = os.path.join(OUTPUT_DIR, f"{sp}_mean_prediction.tif")
        # usar tu utilidad externa
        try:
            generar_mapa_promedio(sp_tifs, mean_out)
        except Exception as e:
            print(f" Error generando promedio para {sp}: {e}")
            continue
        # clasificar y generar PNG semaforo
        class_tif = os.path.join(OUTPUT_DIR, f"{sp}_risk_semaforo.tif")
        png_out = os.path.join(OUTPUT_DIR, f"{sp}_risk_semaforo.png")
        try:
            ok = classify_and_save_semaforo(mean_out, class_tif, png_out, n_classes=5)
            if ok:
                print(f" Mapas tipo semaforo generados para {sp}: {mean_out}, {class_tif}, {png_out}")
        except Exception as e:
            print(f" Error clasificando/guardando semaforo para {sp}: {e}")

    print("\n Pipeline finalizado. Revisa:", OUTPUT_DIR)

if __name__ == "__main__":
    # warnings filter para reducir verbosidad de dependencias
    warnings.filterwarnings("ignore")
    main()
