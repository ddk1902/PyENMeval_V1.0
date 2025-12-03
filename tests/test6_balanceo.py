# tests/test6_balanceo.py
import numpy as np
import pandas as pd
import geopandas as gpd
import os
import glob as gb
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
thinning_km = 2

# ===============================
# 1. CARGAR DATOS DE OCURRENCIA
# ===============================
occs = pd.read_csv(input_csv)

# Crear GeoDataFrame (para coherencia con resto del flujo)
gdf = gpd.GeoDataFrame(
    occs,
    geometry=gpd.points_from_xy(occs[lon_col], occs[lat_col]),
    crs="EPSG:4326"
)

species_list = gdf['species'].unique()
years = sorted(gdf['year'].unique())

# ===============================
# 2. ASIGNAR REGIÓN SEGÚN LONGITUD
# ===============================
occs['region'] = np.where(occs['lon'] < -58.3, 'Occidental', 'Oriental')

print("Distribución original por región (todas las especies y años):")
print(occs['region'].value_counts())

# ===============================
# 3. VARIABLES AMBIENTALES
# ===============================
raster_files = sorted(gb.glob(os.path.join(raster_folder, "*.tif")))

# ===============================
# 4. BUCLE PRINCIPAL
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
        # BALANCEO REGIONAL (según región definida por longitud)
        # ============================
        regions = df_sub[region_col].unique()
        if len(regions) == 2:
            group_counts = df_sub[region_col].value_counts()
            min_count = group_counts.min()
            balanced_df = (
                df_sub.groupby(region_col, group_keys=False)
                .apply(lambda x: x.sample(n=min_count, random_state=123))
                .reset_index(drop=True)
            )
            df_sub = balanced_df
            print(f"⚖️ Balanceo regional aplicado {group_counts.to_dict()} → {len(df_sub)} puntos equilibrados")
        else:
            print(f"ℹ️ Solo una región detectada para {sp} {yr}, sin balanceo.")

        # ============================
        # THINNING ADAPTATIVO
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

            if hasattr(enm, 'model') and enm.model is not None:
                out_tif = os.path.join(output_dir, f"{sp}_{yr}_prediction.tif")
                enm.predict_to_raster(raster_files, out_tif)
                print(f"🗺️ Mapa de predicción generado: {out_tif}")
            else:
                print(f"⚠️ No se generó modelo válido para {sp} {yr}")

        except Exception as e:
            print(f"❌ Error al evaluar {sp} {yr}: {e}")

print("\n🏁 Proceso completado con balanceo regional (basado en longitud).")
