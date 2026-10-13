# pyenmeval/enmevaluate.py
# Versión revisada por ChatGPT para evitar errores de shape y validaciones
import numpy as np
import pandas as pd
import geopandas as gpd
import rasterio
import os
from scipy.spatial import distance_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import KFold
from sklearn.metrics import roc_auc_score

# FASE 36.2: feature_class -> feature_generation -> design matrix -> learner.
# Solo se reutiliza la API existente; no se implementa MaxNet/glmnet.
try:
    from pyenmeval.feature_generation import (
        fit_feature_schema,
        generate_features_transform,
    )
except ImportError:  # fallback cuando se importa como modulo suelto
    from feature_generation import (
        fit_feature_schema,
        generate_features_transform,
    )

# FASE 36.3: MaxNetModel como envolvente del backend LogisticRegression.
try:
    from pyenmeval.maxnet_model import MaxNetModel
except ImportError:  # fallback cuando se importa como modulo suelto
    from maxnet_model import MaxNetModel

#: FASE 36.2: valores de feature_class soportados (normalizados a minusculas).
#: Se acepta cualquier combinacion de 'l'/'q'/'h' reconocida por
#: feature_generation._normalize_feature_class; como minimo "l", "lq", "lqh".
#: None significa modo crudo (backward compatibility: comportamiento anterior).
_FEATURE_CLASS_VALID = {"l", "q", "h", "lq", "lh", "qh", "lqh"}


def _validate_feature_class_36_2(feature_class):
    """Valida feature_class para FASE 36.2. Devuelve codigo normalizado o None."""
    if feature_class is None:
        return None
    if not isinstance(feature_class, str):
        raise ValueError(
            f"Invalid feature_class={feature_class!r}: must be a string "
            "like 'L', 'LQ' or 'LQH' (or None for raw variables)."
        )
    code = "".join(c for c in feature_class.lower() if c in "lqh")
    # Debe estar compuesto solo por l/q/h y ser un codigo soportado.
    raw_letters = "".join(c for c in feature_class.lower() if c.strip())
    if not code or any(c not in "lqh" for c in feature_class.lower()):
        raise ValueError(
            f"Invalid feature_class={feature_class!r}: must be a combination "
            "of 'L', 'Q', 'H' (e.g. 'L', 'LQ', 'LQH')."
        )
    # Orden canonico lqh (igual que feature_generation).
    canonical = "".join(c for c in "lqh" if c in set(code))
    if canonical not in _FEATURE_CLASS_VALID:
        raise ValueError(
            f"Invalid feature_class={feature_class!r}: must be a combination "
            "of 'L', 'Q', 'H' (e.g. 'L', 'LQ', 'LQH')."
        )
    return canonical

# ------------------------------
# VALIDATIONS
# ------------------------------
def validate_occurrences(df: pd.DataFrame, require_species_year: bool = False):
    """
    Valida un DataFrame de ocurrencias.
    Requiere al menos 'lon' y 'lat'. Si require_species_year=True exige 'species' y 'year'.
    """
    minimal = ['lon', 'lat']
    missing_min = [c for c in minimal if c not in df.columns]
    if missing_min:
        raise ValueError(f"Missing minimal columns in occurrence DataFrame: {missing_min}")
    if require_species_year:
        extra = ['species', 'year']
        missing_extra = [c for c in extra if c not in df.columns]
        if missing_extra:
            raise ValueError(f"Missing columns in occurrence DataFrame: {missing_extra}")
    if df.empty:
        raise ValueError("The DataFrame of occurrences is empty.")
    # ok
    return True

def validate_gdf_crs(gdf: gpd.GeoDataFrame):
    if gdf.crs is None:
        raise ValueError("GeoDataFrame does not have a defined CRS. Use gdf.set_crs(epsg=XXXX).")
    return True

def validate_min_points(df: pd.DataFrame, min_points: int = 5):
    if len(df) < min_points:
        raise ValueError(f"Insufficient data: {len(df)} points. At least {min_points} required.")
    return True

def validate_rasters(raster_paths: list):
    if not raster_paths:
        raise ValueError("Raster list is empty.")
    for r in raster_paths:
        if not os.path.exists(r):
            raise FileNotFoundError(f"Raster not found: {r}")
        try:
            with rasterio.open(r) as src:
                # check single band is recommended but allow multi-band with warning
                if src.count < 1:
                    raise ValueError(f"Raster {r} has no bands.")
        except Exception as e:
            raise ValueError(f"Unable to open raster {r}: {e}")
    return True

# ------------------------------
# AUX FUNCTIONS
# ------------------------------
def _thin_distance_once(coords, min_dist):
    n = coords.shape[0]
    keep = []
    removed = np.zeros(n, dtype=bool)
    distm = distance_matrix(coords, coords)
    np.fill_diagonal(distm, np.inf)
    for i in range(n):
        if removed[i]:
            continue
        keep.append(i)
        too_close = np.where(distm[i] < min_dist)[0]
        removed[too_close] = True
    return np.array(keep, dtype=int)

def thin_points(presences, distance=5000):
    """
    presences: DataFrame con 'lon','lat' (en la misma CRS / unidades que distance)
    distance: en las mismas unidades que lon/lat (si lon/lat en grados, usar otro método)
    """
    pres = presences.copy().reset_index(drop=True)
    if ('lon' not in pres.columns) or ('lat' not in pres.columns):
        raise ValueError("thin_points requires columns 'lon' and 'lat' in presences DataFrame.")
    coords = pres[['lon', 'lat']].values
    if len(coords) == 0:
        return pres
    keep_idx = _thin_distance_once(coords, distance)
    thinned = pres.iloc[keep_idx].reset_index(drop=True)
    print(f"🔹 Thinning: {len(pres)} → {len(thinned)} puntos (distance={distance})")
    return thinned

def stratified_downsample_by_region(gdf, region_col, target_n=None, random_state=42):
    np.random.seed(random_state)
    if region_col not in gdf.columns:
        raise ValueError(f"Region column '{region_col}' not found in GeoDataFrame.")
    counts = gdf[region_col].value_counts()
    if target_n is None:
        target_n = int(counts.min())
    sampled_list = []
    for region, cnt in counts.items():
        sub = gdf[gdf[region_col] == region]
        if len(sub) <= target_n:
            sampled_list.append(sub.copy())
        else:
            sampled_list.append(sub.sample(n=target_n, random_state=random_state))
    result = pd.concat(sampled_list, ignore_index=True)
    return gpd.GeoDataFrame(result, geometry='geometry', crs=gdf.crs)

def generate_background(presences, n=1000, seed=None, buffer=0.1, x_col='lon', y_col='lat'):
    if seed is not None:
        np.random.seed(seed)
    xmin, xmax = presences[x_col].min(), presences[x_col].max()
    ymin, ymax = presences[y_col].min(), presences[y_col].max()
    dx = (xmax - xmin) * buffer
    dy = (ymax - ymin) * buffer
    xmin, xmax = xmin - dx, xmax + dx
    ymin, ymax = ymin - dy, ymax + dy
    bg_x = np.random.uniform(xmin, xmax, n)
    bg_y = np.random.uniform(ymin, ymax, n)
    return pd.DataFrame({x_col: bg_x, y_col: bg_y})

def extract_raster_values(points_df, raster_files):
    """
    Extrae valores de una lista de rasters en las coordenadas (lon,lat) del points_df.
    Devuelve array shape (n_points, n_vars).
    """
    if len(raster_files) == 0:
        raise ValueError("No raster files provided to extract_raster_values.")
    values = []
    for raster_path in raster_files:
        with rasterio.open(raster_path) as src:
            coords = [(x,y) for x,y in zip(points_df['lon'], points_df['lat'])]
            vals = [v[0] if isinstance(v, (list, tuple, np.ndarray)) else v for v in src.sample(coords)]
            # ensure val is scalar per raster (if multi-band, sample returns tuples)
            if isinstance(vals[0], (list, tuple, np.ndarray)):
                # if raster has multiple bands, pick first band (user should pass single-band rasters)
                vals = [v[0] for v in vals]
            values.append(vals)
    arr = np.array(values).T  # shape: n_points x n_rasters
    return arr

# ------------------------------
# MAIN CLASS
# ------------------------------
class ENMevaluate:
    def __init__(self, occ_df, env_values, bg_df, k=5, partition_method="kfold",
                 thin_distance=None, balance_region_col=None, seed=42,
                 feature_class=None):
        """
        occ_df: DataFrame or GeoDataFrame con al menos 'lon' y 'lat'. Puede incluir 'species' y 'year'.
        env_values: array-like (n_pres x n_vars) resultante de extract_raster_values para las presencias.
        bg_df: DataFrame de puntos de fondo (con lon/lat) o array de valores ambientales (n_bg x n_vars).
        feature_class: FASE 36.2 -- configuracion explicita de features
            ('L', 'LQ', 'LQH', ... combinaciones de L/Q/H, case-insensitive).
            None (default) = modo crudo (backward compatibility: se entrega
            X cruda al learner, comportamiento anterior). No se introduce
            silenciosamente LQH como default.
        """
        # validación flexible: al menos lon/lat
        validate_occurrences(occ_df, require_species_year=False)
        if isinstance(occ_df, gpd.GeoDataFrame):
            validate_gdf_crs(occ_df)
        if len(occ_df) < 1:
            raise ValueError("occ_df must contain at least 1 presence.")

        # Normalizar env_values y bg_df a numpy arrays de shape (n, m)
        X = np.array(env_values)
        if X.ndim == 1:
            X = X.reshape(-1, 1)

        # bg_df puede ser DataFrame (lon/lat) o directamente array de env values
        if isinstance(bg_df, pd.DataFrame) and {'lon','lat'}.issubset(bg_df.columns):
            # extracción no realizada: user passed points instead of env values -> error
            raise ValueError("bg_df appears to be coordinates DataFrame. Please pass background environmental values (use extract_raster_values on bg points).")
        B = np.array(bg_df)
        if B.ndim == 1:
            B = B.reshape(-1, 1)

        # comprobar que num variables coincide
        if X.shape[1] != B.shape[1]:
            raise ValueError(f"Dimension mismatch: pres env_values has {X.shape[1]} variables but bg has {B.shape[1]}. Make sure you sampled the same rasters in the same order.")

        # asignar atributos
        self.occ_df = occ_df.reset_index(drop=True).copy()
        self.env_values = X
        self.bg_df = B
        self.k = int(k)
        self.partition_method = partition_method
        self.thin_distance = thin_distance
        self.balance_region_col = balance_region_col
        self.seed = seed
        # FASE 36.2: configuracion explicita de features (None = crudo).
        self.feature_class = _validate_feature_class_36_2(feature_class)
        # Schema congelado en training para reuso en prediction (PASO 5).
        self.feature_schema_ = None
        self.feature_names_ = None
        self._model_schemas = {}
        self.models = []
        self.results = None
        self.model = None

        # thinning (si se solicita, presumes coords ya en unidades apropiadas)
        if self.thin_distance is not None:
            self.occ_df = thin_points(self.occ_df, self.thin_distance)

        # regional balancing (si se solicita)
        if self.balance_region_col is not None:
            if not isinstance(self.occ_df, gpd.GeoDataFrame):
                raise ValueError("balance_region_col requires a GeoDataFrame occ_df.")
            self.occ_df = stratified_downsample_by_region(self.occ_df, self.balance_region_col)

    # -------------------------------
    # PRIVATE
    # -------------------------------
    # -------------------------------
    # PRIVATE - FASE 36.2 feature pipeline
    # -------------------------------
    def _var_names(self, n_vars):
        return [f"var{j}" for j in range(n_vars)]

    def _fit_transform_train(self, raw_train):
        """Fit schema on TRAINING raw data and return (X_feat, schema).

        Usa unicamente la API existente (fit_feature_schema +
        generate_features_transform); no duplica generacion de features.
        """
        schema = fit_feature_schema(
            raw_train,
            feature_class=self.feature_class,
            var_names=self._var_names(raw_train.shape[1]),
        )
        X_feat, _ = generate_features_transform(raw_train, schema)
        return X_feat, schema

    def _transform_with_schema(self, raw, schema):
        """Transforma datos nuevos con un schema congelado (knots NO recalculados)."""
        X_feat, _ = generate_features_transform(raw, schema)
        return X_feat

    def _schema_for_model(self, model):
        return self._model_schemas.get(id(model)) if model is not None else None

    def _sync_best_schema(self):
        """Apunta feature_schema_ al schema del modelo ganador (PASO 5)."""
        if self.feature_class is None or self.model is None:
            if self.feature_class is None:
                self.feature_schema_ = None
                self.feature_names_ = None
            else:
                schema = self._schema_for_model(self.model)
                self.feature_schema_ = schema
                self.feature_names_ = list(schema["feature_names"]) if schema else None
            return
        schema = self._schema_for_model(self.model)
        self.feature_schema_ = schema
        self.feature_names_ = list(schema["feature_names"]) if schema else None

    def predict_proba(self, env_new):
        """Predice con datos crudos nuevos reutilizando el schema de training.

        X_new raw -> existing training schema -> transform -> predict_proba.
        """
        if self.model is None:
            raise ValueError("You must have a valid trained model before predicting.")
        raw = np.asarray(env_new, dtype=float)
        if raw.ndim == 1:
            raw = raw.reshape(1, -1)
        if self.feature_class is None:
            return self.model.predict_proba(raw)[:, 1]
        if self.feature_schema_ is None:
            raise ValueError("No feature schema stored from training.")
        X_feat = self._transform_with_schema(raw, self.feature_schema_)
        # MaxNetModel.predict_proba devuelve P(clase=1) 1-D directamente.
        return self.model.predict_proba(X_feat)

    def transform_features(self, env_new, schema=None):
        """Expone la transformacion con schema congelado (util para tests)."""
        schema = schema if schema is not None else self.feature_schema_
        if schema is None:
            raise ValueError("No feature schema available.")
        return self._transform_with_schema(np.asarray(env_new, dtype=float), schema)

    def _train_maxent(self, train_idx, X_all, y_all):
        train_y = y_all[train_idx]
        if len(np.unique(train_y)) < 2:
            raise ValueError("Training set contains only one class.")
        if self.feature_class is None:
            train_X = X_all[train_idx]
            model = LogisticRegression(solver='liblinear', max_iter=2000)
            model.fit(train_X, train_y)
            return model
        # FASE 36.2: feature_class -> generate_features -> design matrix -> learner.
        raw_train = X_all[train_idx]
        X_feat, schema = self._fit_transform_train(raw_train)
        # FASE 36.3: MaxNetModel como envolvente, LogisticRegression como backend_.
        model = MaxNetModel(
            feature_schema=schema,
            feature_names=schema.get("feature_names"),
        )
        model.fit(X_feat, train_y)
        # Registrar el schema de este fold para prediccion posterior.
        self._model_schemas[id(model)] = schema
        return model

    def _predict_proba_on_indices(self, model, idx, X_all):
        if self.feature_class is None:
            return model.predict_proba(X_all[idx])[:, 1]
        schema = self._schema_for_model(model)
        if schema is None:
            raise ValueError("No feature schema stored for this model.")
        X_feat = self._transform_with_schema(X_all[idx], schema)
        # MaxNetModel.predict_proba devuelve P(clase=1) 1-D directamente.
        return model.predict_proba(X_feat)

    # -------------------------------
    # PUBLIC: K-FOLD
    # -------------------------------
    def run_kfold(self):
        """
        K-fold over presences (folds on presences) and always using background in training.
        """
        X = self.env_values
        B = self.bg_df
        X_all = np.vstack([X, B])
        y_all = np.concatenate([np.ones(len(X)), np.zeros(len(B))])

        occ_n = len(self.occ_df)
        occ_indices = np.arange(occ_n)
        bg_indices = np.arange(occ_n, occ_n + len(B))

        k = min(self.k, occ_n) if occ_n > 1 else 1
        if k < 2:
            raise ValueError("Not enough presences to perform k-fold. Reduce k or use jackknife.")

        kf = KFold(n_splits=k, shuffle=True, random_state=self.seed)
        fold_results = []
        self.models = []
        self._model_schemas = {}

        for i, (train_occ_idx, test_occ_idx) in enumerate(kf.split(occ_indices)):
            train_idx = np.concatenate([train_occ_idx, bg_indices]).astype(int)
            # para test, tomamos presencias de test + un subconjunto de bg para AUC
            n_test_bg = min(len(B), max(1, len(test_occ_idx) * 10))
            test_bg_idx = np.random.default_rng(self.seed + i).choice(bg_indices, size=n_test_bg, replace=False)
            test_idx = np.concatenate([test_occ_idx, test_bg_idx]).astype(int)

            try:
                model = self._train_maxent(train_idx, X_all, y_all)
                self.models.append(model)
            except Exception as e:
                print(f"Error fold {i+1} training: {e}")
                self.models.append(None)
                fold_results.append({'fold': i+1, 'auc': np.nan, 'omission_rate': np.nan})
                continue

            y_true = y_all[test_idx]
            y_score = self._predict_proba_on_indices(model, test_idx, X_all)

            if np.allclose(y_score, y_score[0]):
                # prevenir predicciones constantes
                y_score = y_score + np.random.normal(0, 1e-8, size=y_score.shape)

            auc_val = roc_auc_score(y_true, y_score) if len(np.unique(y_true)) > 1 else np.nan
            pres_scores = y_score[:len(test_occ_idx)]
            omission = np.mean((pres_scores < 0.5).astype(int)) if len(pres_scores) > 0 else np.nan

            fold_results.append({'fold': i+1, 'auc': auc_val, 'omission_rate': omission})
            print(f"Fold {i+1}: AUC={auc_val}, omission={omission}")

        self.results = pd.DataFrame(fold_results)
        valid = self.results.dropna(subset=['auc'])
        if valid.empty or valid['auc'].max() <= 0:
            print("No valid folds (AUC not calculable or <= 0).")
            self.model = None
            self._sync_best_schema()
            return self.results

        best_row = valid.loc[valid['auc'].idxmax()]
        best_fold_number = int(best_row['fold'])
        self.model = self.models[best_fold_number - 1]
        self._sync_best_schema()
        print(f"🏆 Best fold: {best_fold_number} (AUC={best_row['auc']})")
        return self.results

    # -------------------------------
    # PUBLIC: JACKKNIFE
    # -------------------------------
    def run_jackknife(self):
        X = self.env_values
        B = self.bg_df
        X_all = np.vstack([X, B])
        y_all = np.concatenate([np.ones(len(X)), np.zeros(len(B))])

        occ_n = len(self.occ_df)
        if occ_n < 2:
            raise ValueError("Jackknife requires at least 2 presences.")

        fold_results = []
        self.models = []
        self._model_schemas = {}

        for i in range(occ_n):
            train_occ_idx = np.delete(np.arange(occ_n), i)
            test_occ_idx = np.array([i])
            train_idx = np.concatenate([train_occ_idx, np.arange(occ_n, occ_n + len(B))]).astype(int)
            # test: la presencia dejada fuera + un subconjunto de bg
            n_test_bg = min(len(B), max(1, len(test_occ_idx) * 10))
            test_bg_idx = np.random.default_rng(self.seed + i).choice(np.arange(occ_n, occ_n + len(B)), size=n_test_bg, replace=False)
            test_idx = np.concatenate([test_occ_idx, test_bg_idx]).astype(int)

            try:
                model = self._train_maxent(train_idx, X_all, y_all)
                self.models.append(model)
            except Exception as e:
                print(f"Error jackknife fold {i+1} training: {e}")
                self.models.append(None)
                fold_results.append({'fold': i+1, 'auc': np.nan, 'omission_rate': np.nan})
                continue

            y_true = y_all[test_idx]
            y_score = self._predict_proba_on_indices(model, test_idx, X_all)
            if np.allclose(y_score, y_score[0]):
                y_score = y_score + np.random.normal(0, 1e-8, size=y_score.shape)
            auc_val = roc_auc_score(y_true, y_score) if len(np.unique(y_true)) > 1 else np.nan
            pres_scores = y_score[:len(test_occ_idx)]
            omission = np.mean((pres_scores < 0.5).astype(int)) if len(pres_scores) > 0 else np.nan

            fold_results.append({'fold': i+1, 'auc': auc_val, 'omission_rate': omission})
            print(f"Jackknife fold {i+1}: AUC={auc_val}, omission={omission}")

        self.results = pd.DataFrame(fold_results)
        valid = self.results.dropna(subset=['auc'])
        if valid.empty:
            self.model = None
            print("No valid jackknife folds.")
            return self.results

        best_idx = int(valid['auc'].idxmax())
        best_row = valid.loc[valid['auc'].idxmax()]
        best_fold_number = int(best_row['fold'])
        self.model = self.models[best_fold_number - 1]
        self._sync_best_schema()
        print(f"🏆 Best jackknife fold: {best_fold_number} (AUC={best_row['auc']})")
        return self.results

    # -------------------------------
    # PUBLIC: BLOCK
    # -------------------------------
    def run_block(self, block_labels):
        if len(block_labels) != len(self.occ_df):
            raise ValueError("block_labels must have the same length as occ_df")

        X = self.env_values
        B = self.bg_df
        X_all = np.vstack([X, B])
        y_all = np.concatenate([np.ones(len(X)), np.zeros(len(B))])

        unique_blocks = np.unique(block_labels)
        fold_results = []
        self.models = []
        self._model_schemas = {}

        for i, blk in enumerate(unique_blocks):
            test_occ_idx = np.where(block_labels == blk)[0]
            train_occ_idx = np.where(block_labels != blk)[0]
            train_idx = np.concatenate([train_occ_idx, np.arange(len(X), len(X)+len(B))]).astype(int)
            n_test_bg = min(len(B), max(1, len(test_occ_idx) * 10))
            test_bg_idx = np.random.default_rng(self.seed + i).choice(np.arange(len(X), len(X)+len(B)), size=n_test_bg, replace=False)
            test_idx = np.concatenate([test_occ_idx, test_bg_idx]).astype(int)

            try:
                model = self._train_maxent(train_idx, X_all, y_all)
                self.models.append(model)
            except Exception as e:
                print(f"Error block fold {i+1} training: {e}")
                self.models.append(None)
                fold_results.append({'fold': i+1, 'auc': np.nan, 'omission_rate': np.nan})
                continue

            y_true = y_all[test_idx]
            y_score = self._predict_proba_on_indices(model, test_idx, X_all)
            if np.allclose(y_score, y_score[0]):
                y_score = y_score + np.random.normal(0, 1e-8, size=y_score.shape)
            auc_val = roc_auc_score(y_true, y_score) if len(np.unique(y_true)) > 1 else np.nan
            pres_scores = y_score[:len(test_occ_idx)]
            omission = np.mean((pres_scores < 0.5).astype(int)) if len(pres_scores) > 0 else np.nan

            fold_results.append({'fold': i+1, 'auc': auc_val, 'omission_rate': omission})
            print(f"Block fold {i+1}: AUC={auc_val}, omission={omission}")

        self.results = pd.DataFrame(fold_results)
        valid = self.results.dropna(subset=['auc'])
        if valid.empty:
            self.model = None
            print("No valid block folds.")
            return self.results

        best_row = valid.loc[valid['auc'].idxmax()]
        best_fold_number = int(best_row['fold'])
        self.model = self.models[best_fold_number - 1]
        self._sync_best_schema()
        print(f"🏆 Best block: {best_fold_number} (AUC={best_row['auc']})")
        return self.results

    # -------------------------------
    # PREDICTION
    # -------------------------------
    def predict_to_raster(self, raster_files, output_path):
        validate_rasters(raster_files)
        if self.model is None:
            raise ValueError("You must have a valid trained model before predicting.")

        # stack rasters into env_stack (n_pixels x n_vars)
        env_stack = []
        for raster_path in raster_files:
            with rasterio.open(raster_path) as src:
                data = src.read(1)
                env_stack.append(data.flatten())
                profile = src.profile

        env_stack = np.array(env_stack).T  # n_pixels x n_vars
        if env_stack.shape[1] != self.env_values.shape[1]:
            raise ValueError(f"Prediction rasters have {env_stack.shape[1]} vars but model expects {self.env_values.shape[1]} vars.")

        print(f"Predicting on {env_stack.shape[0]:,} pixels...")
        if self.feature_class is None:
            y_pred = self.model.predict_proba(env_stack)[:, 1]
        else:
            # PASO 5: X_new raw -> existing training schema -> transform -> predict.
            if self.feature_schema_ is None:
                raise ValueError("No feature schema stored from training.")
            X_feat = self._transform_with_schema(env_stack, self.feature_schema_)
            # MaxNetModel.predict_proba devuelve P(clase=1) 1-D directamente.
            y_pred = self.model.predict_proba(X_feat)
        y_pred_raster = y_pred.reshape(data.shape)

        profile.update(dtype=rasterio.float32, count=1, compress='lzw')
        with rasterio.open(output_path, 'w', **profile) as dst:
            dst.write(y_pred_raster.astype(rasterio.float32), 1)

        print(f"Raster saved: {output_path}")

    def summarize_performance(self):
        if self.results is None:
            raise ValueError("No results available. Run one of the evaluation methods first.")
        summary = {
            'mean_auc': float(self.results['auc'].mean(skipna=True)),
            'std_auc': float(self.results['auc'].std(skipna=True)),
            'mean_omission_rate': float(self.results['omission_rate'].mean(skipna=True)),
            'n_folds': int(len(self.results)),
            'best_auc': float(self.results['auc'].max(skipna=True))
        }
        return pd.DataFrame([summary])

# End of file
