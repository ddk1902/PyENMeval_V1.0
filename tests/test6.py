import pandas as pd
import geopandas as gpd
from shapely.geometry import Point, box
from geopy.distance import geodesic
import os
from pyENMeval import ENMevaluate  # adapta si tu clase se llama diferente

# =========================================================
# 1️⃣ Cargar datos de presencias
# =========================================================
df = pd.read_csv("data/ocurrencias.csv")  # columnas: species, year, longitude, latitude, region
print(f"Total de registros cargados: {len(df)}")

# =========================================================
# 2️⃣ Balancear por región (Oriental vs Occidental)
# =========================================================
def balancear_regional(df):
    if "region" not in df.columns:
        raise ValueError("Falta la columna 'region' (ej. Oriental/Occidental).")
    oriental = df[df["region"].str.lower() == "oriental"]
    occidental = df[df["region"].str.lower() == "occidental"]
    n_min = min(len(oriental), len(occidental))
    if n_min == 0:
        print("⚠️ No se puede balancear: una región no tiene puntos.")
        return df
    oriental_bal = oriental.sample(n=n_min, random_state=42)
    occidental_bal = occidental.sample(n=n_min, random_state=42)
    return pd.concat([oriental_bal, occidental_bal])

df_balanced = balancear_regional(df)
print(f"Balance regional: {len(df_balanced)} puntos")

# =========================================================
# 3️⃣ Thinning por distancia mínima
# =========================================================
def thin_points(df, min_distance_km=5):
    selected = []
    for _, row in df.iterrows():
        coord = (row['latitude'], row['longitude'])
        if all(geodesic(coord, (s['latitude'], s['longitude'])).km >= min_distance_km for s in selected):
            selected.append(row)
    return pd.DataFrame(selected)

df_thinned = thin_points(df_balanced, min_distance_km=5)
print(f"Thinning aplicado: {len(df_balanced)} → {len(df_thinned)} puntos")

# =========================================================
# 4️⃣ (Opcional) Balanceo por grid
# =========================================================
def balance_by_grid(df, resolution=0.05):
    xmin, xmax = df['longitude'].min(), df['longitude'].max()
    ymin, ymax = df['latitude'].min(), df['latitude'].max()
    grid = []
    x = xmin
    while x < xmax:
        y = ymin
        while y < ymax:
            grid.append(box(x, y, x + resolution, y + resolution))
            y += resolution
        x += resolution
    gdf_points = gpd.GeoDataFrame(df, geometry=gpd.points_from_xy(df.longitude, df.latitude))
    gdf_grid = gpd.GeoDataFrame({'geometry': grid})
    result = gpd.sjoin(gdf_points, gdf_grid, how="left")
    selected = result.groupby('index_right').sample(n=1, random_state=42)
    return selected.drop(columns=['geometry', 'index_right'])

df_grid = balance_by_grid(df_balanced)
print(f"Balanceo por grid: {len(df_balanced)} → {len(df_grid)} puntos")

# =========================================================
# 5️⃣ Guardar datasets intermedios
# =========================================================
os.makedirs("data/balanceados", exist_ok=True)
df_balanced.to_csv("data/balanceados/ocurrencias_regional.csv", index=False)
df_thinned.to_csv("data/balanceados/ocurrencias_thinned.csv", index=False)
df_grid.to_csv("data/balanceados/ocurrencias_grid.csv", index=False)

# =========================================================
# 6️⃣ Llamar a ENMevaluate para cada dataset
# =========================================================
for name, dataset in {
    "regional": df_balanced,
    "thinned": df_thinned,
    "grid": df_grid
}.items():
    if len(dataset) < 5:
        print(f"⚠️ Muy pocos puntos para correr {name}")
        continue
    print(f"\n🚀 Ejecutando modelo para método '{name}' con {len(dataset)} puntos...\n")
    try:
        ENMevaluate(
            occurrences=dataset,
            env_vars="data/env_layers/",
            method="auto",
            output_dir=f"outputs/{name}/"
        )
    except Exception as e:
        print(f"❌ Error con método {name}: {e}")
