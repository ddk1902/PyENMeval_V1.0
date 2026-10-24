"""
Integracion controlada de los componentes MaxNet ya validados contra R v0.1.4.

ESTADO
------
Este modulo integra DOS componentes cuya equivalencia con ``maxnet`` R ya fue
DEMOSTRADA numericamente (diferencias ``<= 6.2e-15``):

1. ``addsamplestobackground``  -> ``pyenmeval._maxnet_background``
2. ``predict.maxnet``          -> ``pyenmeval._maxnet_predict``

Lo que NO se integra aqui es el solver L1 vectorial
(``pyenmeval._glmnet_l1_cd``): su equivalencia con glmnet 4.1.10 todavia NO
esta demostrada, asi que queda disponible pero no es el caminho por defecto.

``pyenmeval/maxnet_model.py`` NO se modifica. Este modulo es una via
paralela y explicita, de modo que la produccion conserva su comportamiento
mientras la equivalencia con R se endurece.

ORDEN DE OPERACIONES (maxnet.R L8-20, verbatim)
-----------------------------------------------
``addsamplestobackground`` ocurre ANTES de construir la matriz de diseno, de
modo que los knots, ``varmin/varmax``, ``featuremins/featuremaxs`` y ``reg`` se
calculan sobre el conjunto YA EXTENDIDO. Invertir ese orden cambia el modelo.

    L8-15  addsamplestobackground   -> filas anadidas al final, con p = 0
    L16    mm <- model.matrix(f, data)
    L17    reg <- regfun(p, mm) * regmult
    L18    weights <- p + (1 - p) * 100
    L20    lambda = 10^seq(4,0,len=200) * sum(reg)/length(reg)
                               * sum(p)/sum(weights)
    L28-29 bb <- model$beta[,200];  betas <- bb[bb != 0]
    L30-34 alpha y entropy derivados del background
"""

import numpy as np
from sklearn.linear_model import LogisticRegression

from .config import DEFAULT_RANDOM_STATE
from .maxnet_model import (
    DEFAULT_NKNOTS,
    _check_no_constant_columns,
    build_features,
    compute_hinge_knots,
    compute_threshold_knots,
    validate_feature_class,
)
from ._maxnet_background import preparar_maxnet
from ._maxnet_predict import (
    ModeloMaxNetPredict,
    calcular_alpha_entropy,
    indices_activos,
)
from ._maxnet_reg import compute_penalty_factors

__all__ = ["MaxNetR", "integrar_maxnet"]




class MaxNetR:
    """Flujo ``maxnet`` v0.1.4 con ``addsamplestobackground`` y ``predict.maxnet``.

    ESTADO: INTEGRACION CONTROLADA, NO SUSTITUCION DE PRODUCCION.

    Integra los componentes ya validados numericamente contra R real:

    * ``_maxnet_background`` -- ``addsamplestobackground``;
    * ``_maxnet_predict``    -- ``predict.maxnet`` y ``alpha``/``entropy``;
    * ``_maxnet_reg``        -- ``maxnet.default.regularization``.

    El solver L1 vectorial (``_glmnet_l1_cd``) queda FUERA del camino por
    defecto: su equivalencia con glmnet 4.1.10 aun NO esta demostrada. Por eso
    ``solver="sklearn"`` es el valor por defecto, el mismo que usa
    ``MaxNetModel`` en produccion.

    ``pyenmeval/maxnet_model.py`` NO se modifica: aqui solo se importan sus
    piezas de feature, que ya estaban validadas.
    """

    def __init__(self, feature_class="L", nknots=DEFAULT_NKNOTS,
                 regularization=1.0, addsamplestobackground=True,
                 solver="sklearn", random_state=DEFAULT_RANDOM_STATE,
                 clamp=True, **kwargs_solver):
        self.feature_class = validate_feature_class(feature_class)
        self.nknots = int(nknots)
        self.regularization = float(regularization)
        self.addsamplestobackground = bool(addsamplestobackground)
        self.solver = solver
        self.random_state = random_state
        self.clamp = bool(clamp)
        self.kwargs_solver = dict(kwargs_solver)

        # Estado poblado por fit().
        self.prep = None
        self.predictor = None
        self.lambdas_ = None
        self.reg_ = None
        self._hinge_knots = None
        self._threshold_knots = None
        self._varmin = None
        self._varmax = None
        self.a0 = 0.0
        self.beta_full = None

    def fit(self, X, y):
        """Replica el orden de operaciones de ``maxnet()`` (maxnet.R L8-34)."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()

        # 1. addsamplestobackground (maxnet.R L8-15). OCURRE PRIMERO, antes de
        #    cualquier matriz de diseno: de ahi que los knots y los extremos se
        #    calculen sobre el conjunto YA EXTENDIDO.
        self.prep = preparar_maxnet(X, y, self.addsamplestobackground)
        p = self.prep.p
        X_ext = self.prep.X

        # 2. Matriz de diseno sobre el conjunto extendido (maxnet.R L16).
        if set(self.feature_class) & {"H", "T"}:
            _check_no_constant_columns(X_ext, self.feature_class)

        self._hinge_knots = (
            compute_hinge_knots(X_ext, self.nknots)
            if "H" in self.feature_class else None
        )
        self._threshold_knots = (
            compute_threshold_knots(X_ext, self.nknots)
            if "T" in self.feature_class else None
        )

        # maxnet.R L39-40 calcula varmin/varmax sobre ``data`` ya extendido.
        self._varmin = self.prep.varmin
        self._varmax = self.prep.varmax

        mm = self._construir_features(X_ext, clamp=False)

        # 3. penalty.factor (maxnet.R L17): regfun(p, mm) * regmult.
        self.reg_ = compute_penalty_factors(
            mm, p, feature_class=self.feature_class,
            n_vars=X_ext.shape[1], nknots=self.nknots,
        ) * self.regularization

        # 4. weights = p + (1 - p) * 100 (maxnet.R L18).
        weights = self.prep.weights

        # 5. Trayectoria de lambda y solver (maxnet.R L20).
        if self.solver == "sklearn":
            self._ajustar_sklearn(mm, p, weights)
        elif self.solver == "l1_cd":
            self._ajustar_l1_cd(mm, p, weights)
        else:
            raise ValueError(
                f"solver debe ser 'sklearn' o 'l1_cd', se recibio "
                f"{self.solver!r}."
            )

        # 6. betas, alpha y entropy (maxnet.R L28-34).
        self._construir_predictor(mm, p)
        return self

    def _construir_features(self, X, clamp):
        """Matriz de diseno con las referencias ya fijadas en fit."""
        return build_features(
            X, self.feature_class,
            hinge_knots=self._hinge_knots,
            threshold_knots=self._threshold_knots,
            varmin=self._varmin, varmax=self._varmax,
            clamp=clamp, nknots=self.nknots,
        )


    def _ajustar_sklearn(self, mm, p, weights):
        """Solver de produccion: ``LogisticRegression`` con L1.

        Es el MISMO solver que usa ``MaxNetModel``, de modo que comparar con R
        aisla el efecto de ``addsamplestobackground`` y de la prediccion sin
        introducir una variable extra.
        """
        self.modelo_sk = LogisticRegression(
            penalty="l1",
            solver="liblinear",
            C=1.0 / self.regularization,
            max_iter=1000,
            random_state=self.random_state,
        )
        self.modelo_sk.fit(mm, p, sample_weight=weights)
        self.beta_full = np.asarray(self.modelo_sk.coef_, float).ravel()
        self.a0 = float(np.asarray(self.modelo_sk.intercept_, float).ravel()[0])
        self.lambdas_ = None

    def _ajustar_l1_cd(self, mm, p, weights):
        """Solver L1 vectorial experimental (equivalencia NO demostrada)."""
        from ._glmnet_l1_cd import fit_glmnet_l1_path

        # ``lambda_max`` viaja al solver; el resto se toma de
        # ``kwargs_solver``. Se construye el diccionario para no duplicar
        # claves que aqui ya se fijan.
        kwargs = dict(self.kwargs_solver)
        kwargs.setdefault("lambda_max", 1e4)

        res = fit_glmnet_l1_path(
            mm, p, self.reg_, sample_weight=weights, n_lambda=200, **kwargs
        )
        self.lambdas_ = res.lambdas_
        self.beta_full = np.asarray(res.coef_path_[-1], float)
        self.a0 = float(res.intercept_path_[-1])

    def _construir_predictor(self, mm, p):
        """Deriva ``betas``, ``alpha`` y ``entropy`` (maxnet.R L28-34).

        ``betas`` contiene SOLO los coeficientes no nulos (maxnet.R L29), pero
        ``alpha`` y ``entropy`` se derivan de esos coeficientes sobre el
        background. ``alpha`` NO es el intercepto ``a0`` de glmnet.
        """
        beta = self.beta_full
        activo = indices_activos(beta)
        betas = beta[activo]

        # maxnet.R L31: rr <- predict.maxnet(model, data[p==0,], clamp=F).
        # Con alpha = 0, rr = exp(mm_bg %*% betas) sobre el background.
        #
        # ``clamp=False`` es OBLIGATORIO: R pasa clamp=F en esta llamada, de
        # modo que alpha y entropy se derivan de las features SIN recortar.
        # Aplicar aqui el clamp de featuremins/featuremaxs (L15-16) daria un
        # alpha distinto.
        mm_bg = mm[p == 0]
        alpha, entropy = calcular_alpha_entropy(
            mm_bg, betas, clamp=False, indices=activo,
        )

        self.predictor = ModeloMaxNetPredict(
            beta=betas, alpha=alpha, entropy=entropy, a0=self.a0,
            varmin=self._varmin, varmax=self._varmax,
            featuremin=mm.min(axis=0), featuremax=mm.max(axis=0),
            indices=activo,
        )

    def predict(self, X, type="logistic", clamp=None):
        """Replica ``predict.maxnet(model, newdata, type=...)``.

        El clamp por VARIABLE (``varmin``/``varmax``) se aplica ANTES de
        construir la matriz de diseno, igual que ``predict.maxnet.R`` L5-9. El
        clamp por FEATURE se aplica despues, dentro del predictor, sobre las
        columnas activas (``predict.maxnet.R`` L15-16).
        """
        self._require_fitted()
        if clamp is None:
            clamp = self.clamp
        mm = self._construir_features(np.asarray(X, dtype=float), clamp=clamp)
        # El predictor solo puede recortar por FEATURE: los limites por
        # variable ya se aplicaron a ``X`` antes de construir ``mm``.
        return self.predictor.predict(mm, type=type, clamp=clamp)

    def predict_proba(self, X):
        """Salida ``logistic``, equivalente al uso habitual en PyENMeval."""
        return self.predict(X, type="logistic")

    def get_num_parameters(self, X=None):
        """Coeficientes NO NULOS: la convencion ``model$betas`` de maxnet."""
        self._require_fitted()
        return int(self.predictor.n_activos)

    @property
    def alpha(self):
        self._require_fitted()
        return self.predictor.alpha

    @property
    def entropy(self):
        self._require_fitted()
        return self.predictor.entropy

    @property
    def betas(self):
        self._require_fitted()
        return self.predictor.beta

    @property
    def support(self):
        """Indices de las columnas con coeficiente no nulo."""
        self._require_fitted()
        return self.predictor.indices

    def _require_fitted(self):
        if self.predictor is None:
            raise RuntimeError(
                "El modelo no ha sido ajustado. Llame a fit(X, y) antes de "
                "usar predict() o get_num_parameters()."
            )


def integrar_maxnet(X, y, **kwargs):
    """Atajo: ``MaxNetR(**kwargs).fit(X, y)``."""
    return MaxNetR(**kwargs).fit(X, y)
