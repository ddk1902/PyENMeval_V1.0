# pyenmeval/maxnet_model.py
# FASE 36.3: capa explícita de modelo MaxNet entre ENMevaluate y el
# backend temporal de LogisticRegression.
# FASE 36.5-A: backend experimental optativo GlmnetL1CD (solver="glmnet").
#
# Responsabilidades de esta capa:
#   - encapsular el backend (default sklearn LogisticRegression; opt-in
#     GlmnetL1CD coordinate descent tipo glmnet)
#   - conservar feature_schema_, feature_names_, n_features_in_
#   - recibir / devolver matrices de diseño ALREADY TRANSFORMED
#   - NO generar features, NO calcular knots, NO transformar variables
#     ambientales.
#
# NOTA ARQUITECTÓNICA:
#   El backend LogisticRegression (default) NO es una implementación
#   equivalente de maxnet. Se mantiene como backend de produccion por
#   compatibilidad. El backend solver="glmnet" (GlmnetL1CD) es EXPERIMENTAL
#   y NO se declara equivalente a maxnet/glmnet.
#
# LIMITACIÓN DE LAMBDA (FASE 36.5-A):
#   GlmnetL1CD.fit() requiere una secuencia explicita de lambdas. La politica
#   de generacion/seleccion de lambdas NO se define aqui: queda reservada para
#   la FASE 36.5-B y su estado es NOT_CONFIRMED. Con solver="glmnet" hay que
#   pasar lambdas=... explicitamente a fit(); no se inventa ninguna rejilla.

from __future__ import annotations

import numpy as np

from sklearn.linear_model import LogisticRegression

# FASE 36.5-A: import del solver experimental aislado (mismo patron de
# fallback que usa enmevaluate.py para importar como modulo suelto).
try:
    from pyenmeval._glmnet_l1_cd import (
        GlmnetL1CD,
        make_maxnet_lambda_grid,
        maxnet_default_weights,
    )
except ImportError:  # pragma: no cover - fallback de import como paquete
    from _glmnet_l1_cd import (
        GlmnetL1CD,
        make_maxnet_lambda_grid,
        maxnet_default_weights,
    )

_VALID_SOLVERS = ("sklearn", "glmnet")


class MaxNetModel:
    """Capa de modelo MaxNet (backend sklearn por defecto, opt-in glmnet).

    Parameters
    ----------
    feature_schema, feature_names, n_features_in
        Traza del schema que le dio forma a la matriz de diseno.
    backend
        Objeto estimador explicito. Si se provee, tiene prioridad y se usa
        tal cual (compatibilidad FASE 36.3). Si es None, se construye segun
        ``solver``.
    solver
        "sklearn" (default) -> LogisticRegression(liblinear, max_iter=2000),
        comportamiento identico al previo. "glmnet" (experimental) ->
        GlmnetL1CD (coordinate descent). NO se declara equivalencia con
        maxnet/glmnet.
    """

    def __init__(
        self,
        feature_schema=None,
        feature_names=None,
        backend=None,
        n_features_in=None,
        solver="sklearn",
    ):
        # Estado del modelo MaxNet (traza).
        self.feature_schema_ = feature_schema
        self.feature_names_ = list(feature_names) if feature_names is not None else None
        self.n_features_in_ = int(n_features_in) if n_features_in is not None else None

        if solver not in _VALID_SOLVERS:
            raise ValueError(
                f"solver desconocido: {solver!r}. Use uno de {_VALID_SOLVERS}."
            )
        self.solver = str(solver)

        # Backend: un objeto explicito siempre tiene prioridad (compat 36.3).
        if backend is not None:
            self.backend_ = backend
        elif self.solver == "glmnet":
            # FASE 36.5-A experimental: requiere lambdas explicitos en fit().
            self.backend_ = GlmnetL1CD()
        else:
            # Backend de produccion (temporal LogisticRegression).
            self.backend_ = LogisticRegression(solver="liblinear", max_iter=2000)

    def _is_glmnet(self) -> bool:
        """Detecta el backend por tipo (robusto a backend explicito)."""
        return isinstance(self.backend_, GlmnetL1CD)

    # ------------------------------------------------------------------
    # API pública
    # ------------------------------------------------------------------
    def fit(self, X, y, sample_weight=None, lambdas=None, penalty_factor=None,
            maxnet_grid=False):
        """Ajusta el backend sobre una matriz de diseño ya transformada.

        X: design matrix (n_samples, n_features) ya transformada por el
           schema de entrenamiento. No se genera feature, no se calculan
           knots y no se transforman variables ambientales aquí.
        lambdas: SOLO para solver="glmnet". Secuencia explícita de lambdas
           descendentes.
        maxnet_grid: SOLO para solver="glmnet". Si es True y ``lambdas`` es
           None, construye la rejilla original de maxnet 0.1.4 (FASE 36.5-B)
           a partir de ``penalty_factor`` y del vector binario ``y``
           (presencia/background). Por defecto False: NO se genera ninguna
           rejilla automáticamente (contrato FASE 36.5-A preservado).
        penalty_factor: SOLO para solver="glmnet". Vector ``reg`` crudo por
           feature. Se pasa CRUDO al backend (que lo normaliza internamente
           ``vp = reg*p/sum(reg)``, igual que glmnet) y se usa tal cual en la
           escala de la rejilla (``mean(reg)``). Por defecto: todos 1.
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()

        if self.n_features_in_ is None:
            self.n_features_in_ = X.shape[1]
        elif self.n_features_in_ != X.shape[1]:
            raise ValueError(
                f"MaxNetModel expected {self.n_features_in_} features from the "
                f"training schema, got {X.shape[1]}."
            )

        if self.feature_names_ is None or len(self.feature_names_) != X.shape[1]:
            self.feature_names_ = [f"feature_{j}" for j in range(X.shape[1])]

        if self._is_glmnet():
            if lambdas is None:
                if not maxnet_grid:
                    # FASE 36.5-A: contrato preservado. Sin lambdas explicitos y
                    # sin opt-in explicito (maxnet_grid=True) -> error. penalty_factor
                    # por si solo NO activa la generacion de la rejilla.
                    raise ValueError(
                        "solver='glmnet' requiere 'lambdas' explicitos. La politica "
                        "de generacion/seleccion de lambdas es NOT_CONFIRMED y queda "
                        "reservada para la FASE 36.5-B. Pase lambdas=[...] descendentes, "
                        "o active maxnet_grid=True para usar la rejilla original de "
                        "maxnet 0.1.4 (requiere penalty_factor)."
                    )
                # FASE 36.5-B: rejilla original de maxnet 0.1.4 (opt-in explicito).
                #   10^(seq(4,0,length.out=200)) * mean(reg) * sum(p)/sum(w)
                # El vector de presencia p es y (binario {0,1}); los pesos por
                # defecto son maxnet_default_weights(p) = p+(1-p)*100.
                if not np.all(np.isin(y, (0.0, 1.0))):
                    raise ValueError(
                        "maxnet_grid=True requiere y binario en {0, 1} "
                        "(presencia/background). Pase lambdas explicitos para y "
                        "no binario."
                    )
                pf = (
                    np.ones(X.shape[1], dtype=float)
                    if penalty_factor is None
                    else np.asarray(penalty_factor, dtype=float).ravel()
                )
                lambdas = make_maxnet_lambda_grid(pf, y)
            else:
                lambdas = np.asarray(lambdas, dtype=float).ravel()
            if lambdas.size == 0:
                raise ValueError("lambdas no puede estar vacio.")
            self.backend_.fit(
                X, y, lambdas, sample_weight=sample_weight, penalty_factor=penalty_factor
            )
        elif sample_weight is None:
            self.backend_.fit(X, y)
        else:
            self.backend_.fit(X, y, sample_weight=sample_weight)

        # Persistir el contexto del schema que le dio forma a la matriz.
        self.feature_schema_ = self.feature_schema_ or {}
        self.feature_names_ = list(self.feature_names_)
        self.n_features_in_ = int(self.n_features_in_)
        return self

    def predict_proba(self, X):
        """Devuelve P(clase=1) sobre una matriz de diseño ya transformada."""
        X = np.asarray(X, dtype=float)
        if self.backend_ is None:
            raise ValueError("MaxNetModel has not been fitted.")
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"MaxNetModel expected {self.n_features_in_} features, got {X.shape[1]}."
            )
        if self._is_glmnet():
            # GlmnetL1CD.predict_proba ya devuelve P(clase=1) 1-D.
            return np.asarray(self.backend_.predict_proba(X), dtype=float).ravel()
        # Backend sklearn: matriz (n, 2), tomamos la columna de la clase 1.
        return self.backend_.predict_proba(X)[:, 1]

    def predict(self, X):
        """Predicción de clase sobre una matriz de diseño ya transformada."""
        X = np.asarray(X, dtype=float)
        if self.backend_ is None:
            raise ValueError("MaxNetModel has not been fitted.")
        if X.shape[1] != self.n_features_in_:
            raise ValueError(
                f"MaxNetModel expected {self.n_features_in_} features, got {X.shape[1]}."
            )
        if self._is_glmnet():
            # GlmnetL1CD no tiene predict(): umbral sobre P(clase=1) >= 0.5.
            return (self.predict_proba(X) >= 0.5).astype(float)
        return self.backend_.predict(X)

    @property
    def coef_(self):
        """Coeficientes del backend (passthrough para inspeccion)."""
        return self.backend_.coef_

    @property
    def intercept_(self):
        """Intercepto del backend (passthrough para inspeccion)."""
        return self.backend_.intercept_

    # ------------------------------------------------------------------
    # Representación y serialización básica
    # ------------------------------------------------------------------
    def __repr__(self):
        return (
            f"MaxNetModel(solver={self.solver}, "
            f"backend={type(self.backend_).__name__}, "
            f"n_features={self.n_features_in_}, "
            f"feature_names={len(self.feature_names_) if self.feature_names_ is not None else 0})"
        )

    def get_params(self, deep=False):
        return {
            "feature_schema": self.feature_schema_,
            "feature_names": self.feature_names_,
            "n_features_in": self.n_features_in_,
            "backend": self.backend_,
            "solver": self.solver,
        }