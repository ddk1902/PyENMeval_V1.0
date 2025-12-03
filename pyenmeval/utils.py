# pyenmeval/utils.py
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

def spatial_thinning(occ_df, min_distance):
    """
    Performs spatial thinning of presence records.
    
    Parameters
    ----------
 occ_df : pd.DataFrame
 DataFrame with columns ['x', 'y'] of coordinates.
 min_distance : float
 Minimum distance between records (in the same units of x,y).
    
    Returns
    -------
 pd.DataFrame
 DataFrame with the selected presence records after thinning.
    """
    if len(occ_df) == 0:
        return occ_df
    
    coords = occ_df[['x', 'y']].to_numpy()
    tree = cKDTree(coords)
    
    keep = np.ones(len(coords), dtype=bool)
    
    for i in range(len(coords)):
        if not keep[i]:
            continue
        # Seek neighbors in min_distance
        neighbors = tree.query_ball_point(coords[i], r=min_distance)
        neighbors.remove(i)  # delete a same point
        keep[neighbors] = False  # eliminating neighbors that are too close
    
    return occ_df[keep].reset_index(drop=True)
import rasterio
import numpy as np
import glob
import os
from rasterio.plot import show
import matplotlib.pyplot as plt

def generar_media_y_riesgo(input_dir, output_dir):
    os.makedirs(output_dir, exist_ok=True)
    especies = [os.path.basename(f).split("_")[0] for f in glob.glob(f"{input_dir}/*.tif")]
    especies = sorted(list(set(especies)))

    for especie in especies:
        archivos = glob.glob(f"{input_dir}/{especie}_*.tif")
        if not archivos:
            continue

        # Leer el primer archivo como base
        with rasterio.open(archivos[0]) as src:
            profile = src.profile
            stack = np.zeros((len(archivos), src.height, src.width))
            for i, path in enumerate(archivos):
                with rasterio.open(path) as r:
                    stack[i] = r.read(1)

        # Media de las predicciones
        media = np.nanmean(stack, axis=0)

        # Estratificación tipo semáforo
        riesgo = np.zeros_like(media)
        riesgo[media < 0.33] = 1   # Bajo
        riesgo[(media >= 0.33) & (media < 0.66)] = 2  # Medio
        riesgo[media >= 0.66] = 3  # Alto

        # Guardar raster de media
        out_media = os.path.join(output_dir, f"{especie}_media.tif")
        out_riesgo = os.path.join(output_dir, f"{especie}_riesgo.tif")

        with rasterio.open(out_media, "w", **profile) as dst:
            dst.write(media, 1)
        with rasterio.open(out_riesgo, "w", **profile) as dst:
            dst.write(riesgo, 1)

        # Visualización tipo semáforo
        plt.figure(figsize=(6, 5))
        plt.imshow(riesgo, cmap='RdYlGn', vmin=1, vmax=3)
        plt.title(f"Riesgo de presencia - {especie}")
        plt.colorbar(label="1=Bajo | 2=Medio | 3=Alto")
        plt.tight_layout()
        plt.savefig(os.path.join(output_dir, f"{especie}_mapa_riesgo.png"))
        plt.close()

        print(f"✅ {especie}: mapa medio y estratificación guardados en {output_dir}")

# Ejemplo de uso
# generar_media_y_riesgo("outputs/thinned/", "outputs/resumen/")
