import numpy as np
import pandas as pd
import glob as gb
import os
import geopandas as gpd
from pyenmeval.enmevaluate import ENMevaluate, extract_raster_values, generate_background, thin_points

# -------------------------
# 1. Cargar ocurrencias
# -------------------------
occs = pd.read_csv(r"C:/Users/gomez/Desktop/R_Inv01-528/data/processed_data/csv/Dataset_Triatominos_Listo.csv")
lon_col, lat_col = 'lon', 'lat'

# Convertir a GeoDataFrame y proyectar a UTM 3721
occs_gdf = gpd.GeoDataFrame(
    occs,
    geometry=gpd.points_from_xy(occs[lon_col], occs[lat_col]),
    crs="EPSG:4326"
).to_crs("EPSG:3721")

# -------------------------
# 2. Variables ambientales
# -------------------------
raster_folder = r"C:/Users/gomez/Desktop/R_Inv01-528/rasters_GEE/medias_anuales"
raster_files = sorted(gb.glob(os.path.join(raster_folder, "*.tif")))

output_dir = r"C:/Users/gomez/Desktop/R_Inv01-528/resultados_con_python"
os.makedirs(output_dir, exist_ok=True)

# -------------------------
# 3. Configuración
# -------------------------
species_list = occs['species'].unique()
years = occs['year'].unique()
thinning_km = 2  # distancia de thinning

# -------------------------
# 4. Bucle principal
# -------------------------
# ---------------------------------
# Pipeline adaptativo para pyenmeval
# ---------------------------------

for sp in species_list:
    for yr in years:
        df_sub = occs_gdf[(occs_gdf['species'] == sp) & (occs_gdf['year'] == yr)].copy()
        n_points_original = len(df_sub)

        if n_points_original < 5:
            print(f"⚠️ Muy pocos puntos para {sp} {yr} ({n_points_original}), se omite.")
            continue

        # -------------------------
        # THINNING ADAPTATIVO
        # -------------------------
        if n_points_original >= 15:
            df_thinned = thin_points(df_sub, distance=thinning_km * 1000)
            n_thinned = len(df_thinned)
            if n_thinned < 5:
                print(f"📉 {sp} {yr}: thinning dejó muy pocos puntos ({n_thinned}), se usan datos originales.")
                df_thinned = df_sub
            else:
                print(f"📉 {sp} {yr}: thinning aplicado ({n_points_original} → {n_thinned} puntos)")
        else:
            df_thinned = df_sub
            print(f"📍 {sp} {yr}: pocos puntos, sin thinning ({n_points_original} puntos)")

        # -------------------------
        # SELECCIÓN MÉTODO VALIDACIÓN
        # -------------------------
        if len(df_thinned) >= 20:
            method = "block"
        elif len(df_thinned) >= 10:
            method = "kfold"
        else:
            method = "jackknife"
        print(f"📦 {sp} {yr}: usando método de validación '{method}', n={len(df_thinned)}")

        # -------------------------
        # GENERAR BACKGROUND Y EXTRACCIÓN DE VARIABLES
        # -------------------------
        bg_df = generate_background(
            presences=df_thinned.rename(columns={'geometry': 'geom'}),
            n=5000,
            seed=42,
            buffer=0.1,
            x_col='lon',
            y_col='lat'
        )
        env_pres = extract_raster_values(df_thinned.rename(columns={'geometry': 'geom'}), raster_files)
        env_bg = extract_raster_values(bg_df, raster_files)

        # -------------------------
        # EJECUTAR PYENMEVAL SEGÚN MÉTODO
        # -------------------------
        enm = ENMevaluate(
            occ_df=df_thinned[['lon', 'lat']],
            env_values=env_pres,
            bg_df=env_bg,
            k=5  # valor por defecto, se ajusta dentro de run_block/kfold/jackknife
        )

        try:
            if method == "block":
                # Crear folds espaciales automáticamente
                n_blocks_x, n_blocks_y = 2, 2
                xmin, ymin, xmax, ymax = df_thinned.total_bounds
                x_edges = np.linspace(xmin, xmax, n_blocks_x + 1)
                y_edges = np.linspace(ymin, ymax, n_blocks_y + 1)
                df_thinned['block_x'] = np.digitize(df_thinned.geometry.x, x_edges) - 1
                df_thinned['block_y'] = np.digitize(df_thinned.geometry.y, y_edges) - 1
                df_thinned['fold'] = df_thinned['block_x'] + df_thinned['block_y'] * n_blocks_x
                enm.folds = df_thinned['fold'].values
                results = enm.run_kfold()  # run_block se puede implementar igual que run_kfold usando folds
            elif method == "kfold":
                enm.k = min(5, len(df_thinned))  # ajustar k según n presencias
                results = enm.run_kfold()
            else:  # jackknife
                results = enm.run_jackknife()

            # -------------------------
            # GUARDAR RESULTADOS
            # -------------------------
            out_metrics = os.path.join(output_dir, f"{sp}_{yr}_metrics.csv")
            results.to_csv(out_metrics, index=False)
            print(f"✅ Métricas guardadas: {out_metrics}")

            # -------------------------
            # PREDICCIÓN A RASTER
            # -------------------------
            if hasattr(enm, 'model') and enm.model is not None:
                out_raster = os.path.join(output_dir, f"{sp}_{yr}_prediction.tif")
                enm.predict_to_raster(raster_files, out_raster)
                print(f"🗺️ Raster generado: {out_raster}")
            else:
                print(f"⚠️ No se generó modelo válido para {sp} {yr}")

        except Exception as e:
            print(f"❌ Error al evaluar {sp} {yr}: {e}")

print("🏁 Proceso completado.")


