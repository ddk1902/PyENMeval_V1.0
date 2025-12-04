import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import KFold
def run_block(self, min_points_per_block=2):
    """
   Implementation of spatial block cross-validation inspired by ENMeval (R).
   It divides the occurrence area into 4 blocks (2x2) and uses each block as a fold.
    """
    import geopandas as gpd
    from shapely.geometry import Point

    if not hasattr(self, 'occ_df') or self.occ_df is None:
        raise ValueError("Occurrence data (occ_df) with coordinate columns is required for 'block'.")

    occ = self.occ_df.copy()

    # Ensure you have 'lon' and 'lat' columns
    if 'lon' not in occ.columns or 'lat' not in occ.columns:
        raise ValueError("occ_df must have 'lon' and 'lat' columns to use run_block().")

    # Create geometry if it doesn't exist
    if not isinstance(occ, gpd.GeoDataFrame):
        occ = gpd.GeoDataFrame(occ, geometry=gpd.points_from_xy(occ.lon, occ.lat), crs="EPSG:4326")

    # Determine spatial limits
    xmin, ymin, xmax, ymax = occ.total_bounds
    x_edges = np.linspace(xmin, xmax, 3)  # 2 divisions = 3 borders
    y_edges = np.linspace(ymin, ymax, 3)

    # Assign block (0–3)
    occ["block_x"] = np.digitize(occ.geometry.x, x_edges) - 1
    occ["block_y"] = np.digitize(occ.geometry.y, y_edges) - 1
    occ["block_id"] = occ["block_x"] + occ["block_y"] * 2

    # Remove blocks with few points
    block_counts = occ["block_id"].value_counts()
    valid_blocks = block_counts[block_counts >= min_points_per_block].index.tolist()
    if len(valid_blocks) == 0:
        print("No block with enough points, using standard KFold instead.")
        return self.run_kfold()

    fold_results = []
    self.models = []

    # Prepare complete matrices
    X = np.array(self.env_values)
    if X.ndim == 1:
        X = X.reshape(-1, 1)
    y_pres = np.ones(len(occ), dtype=int)

    if self.bg_df is None:
        raise ValueError("bg_df (background) is required for MaxEnt training.")
    bg_array = np.array(self.bg_df)
    if bg_array.ndim == 1:
        bg_array = bg_array.reshape(-1, 1)
    X_all = np.vstack([X, bg_array])
    y_all = np.concatenate([y_pres, np.zeros(len(bg_array), dtype=int)])

    occ_n = len(occ)
    bg_start = occ_n
    bg_indices = np.arange(bg_start, bg_start + len(bg_array))

    #  Execute by block
    for block_id in valid_blocks:
        test_occ_idx = occ.index[occ["block_id"] == block_id].to_numpy()
        train_occ_idx = occ.index[occ["block_id"] != block_id].to_numpy()

        if len(train_occ_idx) < 2:
            print(f"Block {block_id} omitted (insufficient training data).")
            continue

        train_idx = np.concatenate([train_occ_idx, bg_indices]).astype(int)

        # Trainning
        try:
            model = self._train_maxent(train_idx, X_all, y_all)
            self.models.append(model)
        except Exception as e:
            print(f"Error training block  {block_id}: {e}")
            self.models.append(None)
            continue

        # Evaluation
        try:
            y_true = y_all[test_occ_idx]
            y_score = self._predict_proba_on_indices(model, test_occ_idx, X_all)
            auc_val = np.nan
            omission = np.nan
            try:
                auc_val = roc_auc_score(y_true, y_score)
            except Exception:
                pass
            omission = np.mean((y_score < 0.5).astype(int))

            fold_results.append({
                "fold": int(block_id),
                "auc": auc_val,
                "omission_rate": omission
            })
            print(f"Block {block_id}: AUC={auc_val}, omission={omission}")
        except Exception as e:
            print(f"Error evaluating block {block_id}: {e}")

    self.results = pd.DataFrame(fold_results)

    # Select the best model
    valid = self.results.dropna(subset=["auc"])
    if valid.empty:
        print("There are no valid blocks to select the best model.")
        self.model = None
        return self.results

    best_fold = int(valid.loc[valid["auc"].idxmax(), "fold"])
    self.model = self.models[valid.index[valid["auc"].idxmax()]]
    print(f"Best bloque: {best_fold} (AUC={valid['auc'].max()})")

    return self.results
