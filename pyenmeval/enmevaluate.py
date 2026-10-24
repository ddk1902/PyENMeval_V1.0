import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.model_selection import KFold

from .metrics import auc, omission_rate, tss, accuracy, kappa, predicted_presence_sum
from .metrics_aicc import log_likelihood, compute_aicc
from .parameter_grid import generate_parameter_grid
from .block_partition import block_partition
from .checkerboard_partition import checkerboard_partition, checkerboard_partition_2
from .workspace_manager import WorkspaceManager
from .model_selection import summarize_models, compute_delta_aicc, rank_models, select_best_model
from .maxnet_model import MaxNetModel
from .raster_sampling import sample_raster

from pyenmeval.config import set_seed
from pyenmeval.paths import OUTPUTS_DIR
from pyenmeval.spatial_utils import prepare_occurrences


class ENMevaluate:

    def __init__(
        self,
        occ_df,
        bg_df,
        predictors_dir,
        k=5,
        partition_method="random",
        cleanup_workspace=True,
        seed=42
    ):

        set_seed(seed)
        self.seed = seed

        self.occ_df = prepare_occurrences(occ_df)
        self.bg_df = bg_df

        self.predictors_dir = Path(predictors_dir)

        if not self.predictors_dir.exists():
            raise FileNotFoundError(f"Predictors directory not found: {self.predictors_dir}")

        self.k = k
        self.partition_method = partition_method
        self.cleanup_workspace = cleanup_workspace

        self.workspace_manager = WorkspaceManager()

        self.results = None
        self.tuning_results = None
        self.best_model = None
        self.bg_df = self.bg_df.rename(columns={
        "lon": "longitude",
        "lat": "latitude"
       })

    # -----------------------------------
    # PARTITIONING
    # -----------------------------------
    def _get_splits(self):

        if self.partition_method == "random":
            kf = KFold(n_splits=self.k, shuffle=True, random_state=self.seed)
            return list(kf.split(self.occ_df))

        elif self.partition_method in ("block", "checkerboard", "checkerboard2"):
            # Se usan los mismos cortes espaciales que para el background
            # (derivados de las ocurrencias), de modo que ambos conjuntos
            # comparten regions espacialmente equivalentes.
            folds = self._get_spatial_reference_folds()[0]

        else:
            raise ValueError(f"partition_method '{self.partition_method}' no soportado")

        splits = []
        for f in np.unique(folds):
            test_idx = np.where(folds == f)[0]
            train_idx = np.where(folds != f)[0]
            splits.append((train_idx, test_idx))

        return splits

    # -----------------------------------
    # BACKGROUND SPLITS (validacion.bg)
    # -----------------------------------
    # Equivalente conceptual a ``validation.bg = "partition"`` de ENMeval:
    # el background participa en la particion, de modo que cada fold evalua
    # el modelo sobre el grupo de background que corresponde a su region (o a
    # su grupo aleatorio), nunca sobre el background completo ya visto en el
    # entrenamiento.

    def _get_spatial_reference(self):
        """Devuelve la referencia espacial compartida por occ y background.

        Los cortes espaciales se derivan SIEMPRE de las ocurrencias, nunca del
        background. Asi, un ``bg_test`` representa exactamente la region
        espacial del fold de validacion.

        Returns
        -------
        dict
            ``lon_min`` / ``lat_min`` (ancla de la retícula, anchos),
            ``lon_med`` / ``lat_med`` (medianas, solo para ``block``).
        """
        lon = self.occ_df["longitude"].values
        lat = self.occ_df["latitude"].values

        return {
            "lon_min": float(np.min(lon)),
            "lat_min": float(np.min(lat)),
            "lon_med": float(np.median(lon)),
            "lat_med": float(np.median(lat)),
        }

    def _block_folds_for(self, lon, lat, ref):
        """Aplica los cortes de ``block_partition`` a cualquier conjunto."""
        lon = np.asarray(lon, dtype=float)
        lat = np.asarray(lat, dtype=float)

        folds = np.full(len(lon), 3, dtype=int)
        folds[(lon <= ref["lon_med"]) & (lat > ref["lat_med"])] = 0
        folds[(lon > ref["lon_med"]) & (lat > ref["lat_med"])] = 1
        folds[(lon <= ref["lon_med"]) & (lat <= ref["lat_med"])] = 2
        return folds

    def _checkerboard_folds_for(self, lon, lat, ref, cell_size=1.0):
        """Paridad del checkerboard anclada al extent de las ocurrencias.

        Replica la degradacion en cascada de
        ``checkerboard_partition.checkerboard_partition`` usando como origen de
        la retícula la referencia derivada de las ocurrencias, de modo que
        background y ocurrencias compartan exactamente la misma rejilla.
        """
        lon = np.asarray(lon, dtype=float)
        lat = np.asarray(lat, dtype=float)

        lon_idx = np.floor((lon - ref["lon_min"]) / cell_size).astype(int)
        lat_idx = np.floor((lat - ref["lat_min"]) / cell_size).astype(int)

        # 1. Paridad de la retícula (checkerboard canónico).
        folds = ((lon_idx + lat_idx) % 2).astype(int)
        if len(np.unique(folds)) >= 2:
            return folds

        # 2. Mediana del índice de celda combinado.
        cell_index = lon_idx + lat_idx
        folds = self._split_by_median(cell_index)
        if folds is not None:
            return folds

        # 3. Mediana de la coordenada que más varíe.
        if (lon.max() - lon.min()) >= (lat.max() - lat.min()):
            candidates = (lon, lat)
        else:
            candidates = (lat, lon)

        for values in candidates:
            folds = self._split_by_median(values)
            if folds is not None:
                return folds

        # Todos los puntos coinciden: un único grupo (0).
        return np.zeros(len(lon), dtype=int)

    @staticmethod
    def _split_by_median(values):
        """Parte el extent en dos mitades por la mediana, o None si no aplica."""
        if len(np.unique(values)) < 2:
            return None
        folds = (values > np.median(values)).astype(int)
        return folds if len(np.unique(folds)) >= 2 else None

    def _checkerboard2_folds_for(self, lon, lat, ref,
                                 cell_size1=1.0, cell_size2=2.0):
        """Checkerboard de dos retículas: codificación ``2*g1 + g2``."""
        f1 = self._checkerboard_folds_for(lon, lat, ref, cell_size1)
        f2 = self._checkerboard_folds_for(lon, lat, ref, cell_size2)
        return (2 * f1 + f2).astype(int)

    def _get_spatial_reference_folds(self):
        """Folds espaciales de ocurrencias y background con cortes comunes.

        Las ocurrencias y el background se particionan con la MISMA
        referencia espacial (derivada de las ocurrencias), por lo que un grupo
        ``g`` designa la misma region del mapa en ambos conjuntos. Esta
        coherencia es la que permite que ``bg_test`` represente la region
        espacial del fold de validacion.

        Returns
        -------
        tuple
            ``(occ_folds, bg_folds)``: arrays de grupos espaciales.
        """
        ref = self._get_spatial_reference()

        occ_lon = self.occ_df["longitude"].values
        occ_lat = self.occ_df["latitude"].values
        bg_lon = np.asarray(self.bg_df["longitude"], dtype=float)
        bg_lat = np.asarray(self.bg_df["latitude"], dtype=float)

        if self.partition_method == "block":
            occ_folds = self._block_folds_for(occ_lon, occ_lat, ref)
            bg_folds = self._block_folds_for(bg_lon, bg_lat, ref)
        elif self.partition_method == "checkerboard":
            occ_folds = self._checkerboard_folds_for(occ_lon, occ_lat, ref)
            bg_folds = self._checkerboard_folds_for(bg_lon, bg_lat, ref)
        elif self.partition_method == "checkerboard2":
            occ_folds = self._checkerboard2_folds_for(occ_lon, occ_lat, ref)
            bg_folds = self._checkerboard2_folds_for(bg_lon, bg_lat, ref)
        else:
            raise ValueError(
                f"partition_method '{self.partition_method}' no soportado"
            )

        return occ_folds, bg_folds

    def _get_background_splits(self):
        """Particiona el background en los mismos grupos que las ocurrencias.

        Para metodos espaciales el background se asigna por region usando los
        cortes derivados de las ocurrencias. Para ``random`` se reparte en
        ``self.k`` grupos de forma reproducible con ``self.seed``.

        Garantias por cada fold:
            * ``bg_train`` y ``bg_test`` son disjuntos,
            * ``bg_train | bg_test`` es el background completo.

        Returns
        -------
        list of tuple
            Lista de ``(bg_train_idx, bg_test_idx)`` alineada con
            ``_get_splits()``.
        """
        bg_total = len(self.bg_df)
        if bg_total == 0:
            return []

        if self.partition_method == "random":
            # Mismo numero de folds que las ocurrencias (self.k).
            k = max(2, min(self.k, bg_total))
            bg_splits = list(
                KFold(n_splits=k, shuffle=True, random_state=self.seed)
                .split(np.arange(bg_total))
            )
        else:
            # El background hereda los cortes espaciales de las ocurrencias.
            #
            # Los folds se iteran sobre los grupos de las OCURRENCIAS: cada
            # bin de evaluacion debe contener tanto ocurrencias como
            # background. Si se iterara sobre los grupos del background,
            # aparecerian folds sin ocurrencias asociadas (por ejemplo en
            # `checkerboard2`, donde el background puede ocupar mas
            # combinaciones de retícula que las ocurrencias) y el numero de
            # folds dejaria de coincidir con `_get_splits()`.
            occ_folds, bg_folds = self._get_spatial_reference_folds()

            bg_splits = []
            for f in np.unique(occ_folds):
                bg_test_idx = np.where(bg_folds == f)[0]
                bg_train_idx = np.where(bg_folds != f)[0]
                bg_splits.append((bg_train_idx, bg_test_idx))

        return bg_splits

    # -----------------------------------
    # KFOLD (MAXNET)
    # -----------------------------------
    def run_kfold(self, feature_class="LQH", regularization=1, threshold=0.5):

        splits = self._get_splits()
        bg_splits = self._get_background_splits()
        fold_results = []

        for i, (train_idx, test_idx) in enumerate(splits):

            train_occ = self.occ_df.iloc[train_idx]
            test_occ = self.occ_df.iloc[test_idx]

            # CRS correcto
            train_ll = train_occ.to_crs("EPSG:4326")
            test_ll = test_occ.to_crs("EPSG:4326")

            coords_train = [(g.x, g.y) for g in train_ll.geometry]
            coords_test = [(g.x, g.y) for g in test_ll.geometry]

            # --------------------------------------------
            # BACKGROUND DE ENTRENAMIENTO Y DE VALIDACION
            # --------------------------------------------
            # El background se particiona (validation.bg = "partition"): el
            # fold i evalua sobre bg_test y se entrena con bg_train, de modo
            # que nunca se evalua sobre puntos ya vistos en el ajuste.
            if i < len(bg_splits):
                bg_train_idx, bg_test_idx = bg_splits[i]
            else:
                # Salvaguarda: si el background tiene menos grupos que los
                # folds de ocurrencias, se usa el grupo espacial que le toca.
                bg_train_idx, bg_test_idx = bg_splits[-1]

            bg_train = self.bg_df.iloc[bg_train_idx]
            bg_test = self.bg_df.iloc[bg_test_idx]

            coords_bg_train = list(zip(bg_train["longitude"], bg_train["latitude"]))
            coords_bg_test = list(zip(bg_test["longitude"], bg_test["latitude"]))

            # -----------------------------
            # VARIABLES AMBIENTALES
            # -----------------------------
            X_train_pres = sample_raster(self.predictors_dir, coords_train)
            X_test_pres = sample_raster(self.predictors_dir, coords_test)
            X_bg_train = sample_raster(self.predictors_dir, coords_bg_train)
            X_bg_test = sample_raster(self.predictors_dir, coords_bg_test)

            # -----------------------------
            # DATASET
            # -----------------------------
            X_train = np.vstack([X_train_pres, X_bg_train])
            y_train = np.concatenate([np.ones(len(X_train_pres)), np.zeros(len(X_bg_train))])

            X_test = np.vstack([X_test_pres, X_bg_test])
            y_test = np.concatenate([np.ones(len(X_test_pres)), np.zeros(len(X_bg_test))])

            # -----------------------------
            # MODELO MAXNET
            # -----------------------------
            model = MaxNetModel(feature_class, regularization)
            model.fit(X_train, y_train)
            y_pred_train = model.predict_proba(X_train)
            y_pred_test = model.predict_proba(X_test)

            # -----------------------------
            # MÉTRICAS
            # -----------------------------
            auc_train = auc(y_train, y_pred_train)
            auc_test = auc(y_test, y_pred_test)
            auc_diff = auc_train - auc_test

            omission = omission_rate(y_test, y_pred_test, threshold)
            tss_score = tss(y_test, y_pred_test, threshold)
            acc = accuracy(y_test, y_pred_test, threshold)
            kap = kappa(y_test, y_pred_test, threshold)
            pps = predicted_presence_sum(y_pred_test, threshold)

            try:
                logLik = log_likelihood(y_pred_test)
                k = model.get_num_parameters(X_train)
                aicc = compute_aicc(logLik, k, len(y_test))
            except:
                aicc = np.nan

            fold_results.append({
                "fold": i + 1,
                "feature_class": feature_class,
                "regularization": regularization,
                "auc_train": auc_train,
                "auc_test": auc_test,
                "auc_diff": auc_diff,
                "omission_rate": omission,
                "tss": tss_score,
                "accuracy": acc,
                "kappa": kap,
                "predicted_presence_sum": pps,
                "num_parameters": k,
                "aicc": aicc,
                "model": model
            })

        self.results = pd.DataFrame(fold_results)
        return self.results

    # -----------------------------------
    # TUNING
    # -----------------------------------
    def run_tuning(self, feature_classes, regularization_values, threshold=0.5):

        grid = generate_parameter_grid(feature_classes, regularization_values)

        all_results = []

        for _, row in grid.iterrows():
            fc = row["feature_class"]
            rm = row["regularization"]

            print(f"Evaluando FC={fc} RM={rm}")

            fold_results = self.run_kfold(fc, rm, threshold)
            all_results.append(fold_results)

        all_results = pd.concat(all_results, ignore_index=True)

        summary = summarize_models(all_results)
        summary = compute_delta_aicc(summary)
        ranking = rank_models(summary)
        best_model = select_best_model(summary)
        # =====================================
        # RECUPERAR MODELO DEL MEJOR PARÁMETRO
        # =====================================
        best_fc = best_model["feature_class"]
        best_rm = best_model["regularization"]

        # filtrar todos los folds con esos parámetros
        filtered = all_results[
            (all_results["feature_class"] == best_fc) &
            (all_results["regularization"] == best_rm)
        ]

        # tomar el modelo del último fold
        best_trained_model = filtered.iloc[-1]["model"]

        # agregarlo al best_model
        best_model = best_model.copy()
        best_model["model"] = best_trained_model
        self.tuning_results = ranking

        output_path = OUTPUTS_DIR / "tuning_results.csv"
        ranking.to_csv(output_path, index=False)

        if self.cleanup_workspace:
            self.workspace_manager.cleanup()

        return ranking, best_model