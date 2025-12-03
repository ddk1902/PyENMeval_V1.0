import numpy as np
import pandas as pd
import geopandas as gpd
import os
import glob as gb
import rasterio
from rasterio.merge import merge
from rasterio.enums import Resampling
from rasterio import mask
from pyenmeval.enmevaluate import ENMevaluate, extract_raster_values, generate_background, thin_points

# ===============================
# CONFIGURACIÓN INICIAL
# ===============================
input_csv = r"C:/Users/gomez/Desktop/R_Inv01-528/data/processed_data/csv/Dataset_Triatominos_Listo.csv"
raster_folder = r"C:/Users/gomez/Desktop/R_Inv01-528/rasters_GEE/medias_anuales"
output_dir = r"C:/Users/gomez/Desktop/R_Inv01-528/resultados_balanceo_regional_python"
os.makedirs(output_dir, exist_ok=True)

lon_col, lat_col = 'lon', 'lat'
region_col = 'region'
thinning_km = 1.0  # Distancia de thinning en km

# ===============================
# 1. CARGAR DATOS DE OCURRENCIA
# ===============================
occs = pd.read_csv(input_csv)
occs['region'] = np.where(occs['lon'] < -58.3, 'Occidental', 'Oriental')

species_list = occs['species'].unique()
years = sorted(occs['year'].unique())

print("Distribución original por región (todas las especies y años):")
print(occs['region'].value_counts())

# ===============================
# 2. VARIABLES AMBIENTALES
# ===============================
raster_files = sorted(gb.glob(os.path.join(raster_folder, "*.tif")))

# ===============================
# 3. BUCLE PRINCIPAL
# ===============================
for sp in species_list:
    for yr in years:
        df_sub = occs[(occs['species'] == sp) & (occs['year'] == yr)].copy()
        n_points_original = len(df_sub)
        if n_points_original < 5:
            print(f"⚠️ Muy pocos puntos para {sp} {yr} ({n_points_original}), se omite.")
            continue

        print(f"\n🦟 Procesando {sp} {yr} ({n_points_original} ocurrencias totales)")

        # ============================
        # BALANCEO REGIONAL
        # ============================
        regions = df_sub[region_col].unique()
        if len(regions) == 2:
            group_counts = df_sub[region_col].value_counts()
            min_count = group_counts.min()
            df_sub = (
                df_sub.groupby(region_col, group_keys=False)
                .apply(lambda x: x.sample(n=min_count, random_state=123))
                .reset_index(drop=True)
            )
            print(f"⚖️ Balanceo regional aplicado {group_counts.to_dict()} → {len(df_sub)} puntos equilibrados")
        else:
            print(f"ℹ️ Solo una región detectada para {sp} {yr}, sin balanceo.")

        # ============================
        # THINNING
        # ============================
        if len(df_sub) >= 15:
            df_thinned = thin_points(df_sub, distance=thinning_km * 1000)
            if len(df_thinned) < 5:
                print(f"📉 Thinning dejó muy pocos puntos ({len(df_thinned)}), se usan originales.")
                df_thinned = df_sub
            else:
                print(f"📉 Thinning aplicado ({len(df_sub)} → {len(df_thinned)})")
        else:
            df_thinned = df_sub
            print(f"📍 Pocos puntos, sin thinning ({len(df_thinned)})")

        # ============================
        # MÉTODO DE VALIDACIÓN FLEXIBLE
        # ============================
        if len(df_thinned) >= 20:
            method = "block"
        elif len(df_thinned) >= 10:
            method = "kfold"
        else:
            method = "jackknife"

        print(f"📦 Método de validación: {method}, n={len(df_thinned)}")

        # ============================
        # GENERAR PUNTOS DE FONDO
        # ============================
        bg_df = generate_background(
            presences=df_thinned.rename(columns={'geometry': 'geom'}),
            n=5000,
            seed=42,
            buffer=0.1,
            x_col='lon',
            y_col='lat'
        )

        # ============================
        # EXTRAER VARIABLES
        # ============================
        env_pres = extract_raster_values(df_thinned.rename(columns={'geometry': 'geom'}), raster_files)
        env_bg = extract_raster_values(bg_df, raster_files)

        # ============================
        # EJECUTAR ENMevaluate
        # ============================
        enm = ENMevaluate(
            occ_df=df_thinned[['lon', 'lat']],
            env_values=env_pres,
            bg_df=env_bg,
            k=4
        )

        try:
            if method == "block":
                enm.run_block()
            elif method == "kfold":
                enm.run_kfold()
            else:
                enm.run_jackknife()

            summary = enm.summary()
            out_csv = os.path.join(output_dir, f"{sp}_{yr}_metrics.csv")
            summary.to_csv(out_csv, index=False)
            print(f"✅ Resultados guardados en {out_csv}")

            # Mapa de predicción
            if hasattr(enm, 'model') and enm.model is not None:
                out_tif = os.path.join(output_dir, f"{sp}_{yr}_prediction.tif")
                enm.predict_to_raster(raster_files, out_tif)
                print(f"🗺️ Mapa de predicción generado: {out_tif}")
            else:
                print(f"⚠️ No se generó modelo válido para {sp} {yr}")

        except Exception as e:
            print(f"❌ Error al evaluar {sp} {yr}: {e}")

# ===============================
# 4. PROMEDIO Y MAPA DE RIESGO
# ===============================
print("\n📊 Generando mapas promedio y clasificados...")

for sp in species_list:
    species_tifs = sorted(gb.glob(os.path.join(output_dir, f"{sp}_*_prediction.tif")))
    if not species_tifs:
        print(f"⚠️ No se encontraron mapas para {sp}.")
        continue

    datasets = [rasterio.open(fp) for fp in species_tifs]
    arrs = [src.read(1, resampling=Resampling.bilinear) for src in datasets]
    meta = datasets[0].meta.copy()

    # Calcular media ignorando nulos
    mean_arr = np.nanmean(np.stack(arrs), axis=0)

    # Guardar la media como raster
    mean_tif = os.path.join(output_dir, f"{sp}_mean_prediction.tif")
    meta_mean = meta.copy()
    meta_mean.update(dtype=rasterio.float32, count=1, nodata=-9999.0)
    mean_arr_filled = np.where(np.isnan(mean_arr), -9999.0, mean_arr).astype('float32')
    with rasterio.open(mean_tif, "w", **meta_mean) as dst:
        dst.write(mean_arr_filled, 1)

    # Calcular umbrales (breaks) a partir de los valores válidos de la media (ej.: percentiles 33 y 66)
    valid_vals = mean_arr[~np.isnan(mean_arr)]
    if valid_vals.size == 0:
        print(f"⚠️ No hay valores válidos de predicción para {sp}, se omite mapa de riesgo.")
        continue
    breaks = np.percentile(valid_vals, [33, 66])

    # Clasificación tipo semáforo usando la media (0..1 asumido)
    bins = [0, breaks[0], breaks[1], 1]
    classes = np.digitize(mean_arr, bins, right=True)

    # Actualizar metadatos para el raster clasificado
    risk_tif = os.path.join(output_dir, f"{sp}_risk_classified.tif")
    meta_class = meta.copy()
    meta_class.update(
        dtype=rasterio.uint8,
        count=1,
        nodata=0
    )

    # Marcar nodata (sitios sin predicción) como clase 0
    classes = np.where(np.isnan(mean_arr), 0, classes).astype('uint8')

    # Guardar raster clasificado
    with rasterio.open(risk_tif, "w", **meta_class) as dst:
        dst.write(classes, 1)

    print(f"🟩🟨🟥 Mapa de riesgo clasificado generado: {risk_tif}")

print("\n🏁 Proceso completo finalizado con mapas promedio y de riesgo.")
