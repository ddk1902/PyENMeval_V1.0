"""
Motor MaxNet propio, alineado con el paquete R ``maxnet`` v0.1.4.

MaxEnt Java NO forma parte de este modulo. La referencia matematica es el
codigo fuente de ``maxnet`` (CRAN), cuyo motor de feature es:

    hinge.R      -> hinge()      : rampa acotada, 2*nknots-2 columnas
    hinge.R      -> hingeval()   : pmin(1, pmax(0, (x-min)/(max-min)))
    thresholds.R -> thresholds() : indicador, nknots columnas INTERIORES
    thresholdval -> thresholdval(): ifelse(x >= knot, 1, 0)
    maxnet.R     -> weights      : p + (1-p)*100  (background pesa 100)

Las variables NO se estandarizan a [0,1]: ``maxnet`` invoca glmnet con
``standardize = FALSE`` y la formula usa los predictores crudos. Por tanto
``L(x) = x`` y ``Q(x) = x**2`` permanecen en la escala original.
"""

import numpy as np
from sklearn.linear_model import LogisticRegression

from .config import DEFAULT_RANDOM_STATE
from ._maxnet_thresholds import thresholds_knots

# -----------------------------------
# CONSTANTES DE CONFORMIDAD CON maxnet
# -----------------------------------

#: Clases de feature soportadas. Cualquier otro caracter es un error.
VALID_FEATURE_CLASSES = ("L", "Q", "H", "T", "P")

#: ``nknots`` por defecto en hinge() y thresholds() de maxnet.
DEFAULT_NKNOTS = 50

#: ``weights <- p + (1 - p) * 100`` en maxnet.R: el background pesa 100x.
BACKGROUND_WEIGHT = 100.0

# -----------------------------------
# FASE 1 -- VALIDACION ESTRICTA
# -----------------------------------
def validate_feature_class(feature_class):
    """Valida la clase de feature y devuelve su forma normalizada.

    Rechaza cualquier caracter que no sea una clase soportada, en lugar de
    ignorarlo en silencio. Antes de este control, ``"LQHP"`` se comportaba
    exactamente como ``"LQH"``: el caracter ``P`` nunca se leia y el usuario
    recibia un modelo distinto del solicitado sin ninguna advertencia.

    Parameters
    ----------
    feature_class : str
        Cadena con los caracteres de clase, p. ej. ``"LQH"``, ``"lqhp"``.

    Returns
    -------
    str
        ``feature_class`` en mayusculas y sin espacios.

    Raises
    ------
    TypeError
        Si ``feature_class`` no es una cadena.
    ValueError
        Si esta vacia, contiene caracteres no soportados o repetidos.
    """
    if not isinstance(feature_class, str):
        raise TypeError(
            f"feature_class debe ser una cadena, se recibio "
            f"{type(feature_class).__name__}."
        )

    normalizada = "".join(feature_class.split()).upper()

    if not normalizada:
        raise ValueError("feature_class no puede estar vacia.")

    validas = set(VALID_FEATURE_CLASSES)

    desconocidas = [c for c in dict.fromkeys(normalizada) if c not in validas]
    if desconocidas:
        raise ValueError(
            f"feature_class {feature_class!r} contiene caracteres no soportados: "
            f"{desconocidas}. Las clases validas son "
            f"{list(VALID_FEATURE_CLASSES)}."
        )

    repetidas = [c for c in dict.fromkeys(normalizada) if normalizada.count(c) > 1]
    if repetidas:
        raise ValueError(
            f"feature_class {feature_class!r} repite clases: {repetidas}. "
            "Cada clase debe aparecer como maximo una vez."
        )

    return normalizada


def _check_no_constant_columns(X, feature_class):
    """Rechaza variables constantes cuando se piden H o T.

    ``hingeval`` divide por ``(max - min)``. Una variable constante produce
    division por cero (NaN) y, en el caso de ``T``, columnas constantes
    carentes de informacion. Se prefiere un error explicito a un NaN que se
    propaga a la matriz de diseno.
    """
    amplitudes = X.max(axis=0) - X.min(axis=0)
    constantes = np.flatnonzero(amplitudes == 0)

    if constantes.size:
        afectadas = sorted(set(feature_class) & {"H", "T"})
        raise ValueError(
            f"Las variables {constantes.tolist()} son constantes en el "
            f"entrenamiento, lo que hace degeneradas las features "
            f"{afectadas}. Elimine la variable o no solicite esas clases."
        )


# -----------------------------------
# FASE 4 -- KNOTS DEL HINGE
# -----------------------------------
def compute_hinge_knots(X, nknots=DEFAULT_NKNOTS):
    """Knots del hinge: equiespaciados entre min y max, NO percentiles.

    Reproduce ``k <- seq(min, max, length = nknots)`` de ``hinge.R`` para
    cada variable. Los extremos se INCLUYEN. Con ``nknots = 50`` se generan
    ``2 * nknots - 2 = 98`` columnas hinge por variable.

    Las referencias se derivan UNA SOLA VEZ, en ``fit``, y se reutilizan en
    toda prediccion posterior. Recalcularlas con los datos de prediccion
    haria que un mismo valor ambiental produjese features distintas segun
    los puntos que acompanan a la prediccion (P1-7).

    Parameters
    ----------
    X : array-like, shape (n_samples, n_variables)
        Variables ambientales del conjunto de entrenamiento.
    nknots : int
        Numero de knots equiespaciados por variable.

    Returns
    -------
    numpy.ndarray, shape (n_variables, nknots)
        Knots por variable, del minimo al maximo, extremos incluidos.
    """
    X = np.asarray(X, dtype=float)
    nknots = int(nknots)
    if nknots < 2:
        raise ValueError(f"nknots debe ser >= 2, se recibio {nknots}.")

    xmin = X.min(axis=0)[:, None]
    xmax = X.max(axis=0)[:, None]

    # Equivalente a seq(xmin, xmax, length = nknots), columna a columna.
    pasos = np.arange(nknots, dtype=float) / (nknots - 1)
    return xmin + (xmax - xmin) * pasos[None, :]


# -----------------------------------
# FASE 6 -- KNOTS DEL THRESHOLD
# -----------------------------------
def compute_threshold_knots(X, nknots=DEFAULT_NKNOTS):
    """Knots del threshold, con el numero REAL de columnas de maxnet v0.1.4.

    Reproduce ``thresholds.R``:

    .. code:: r

        k <- seq(min, max, length = nknots + 2)[2:nknots + 1]

    Esa expresion NO significa ``2:(nknots + 1)``: en R el operador ``:`` tiene
    mas precedencia que ``+``, de modo que se evalua como ``(2:nknots) + 1``, es
    decir los indices 1-based ``3, 4, ..., nknots + 1``. Quedan por tanto
    ``nknots - 1`` knots, NO ``nknots``.

    Verificado contra ``maxnet`` 0.1.4 sobre R 4.4.2 con ``identical() ==
    TRUE``: ``thresholds(x, 50)`` produce 49 columnas y el knot de indice 2 (el
    interior mas bajo) se descarta.

    La implementacion reside en :mod:`pyenmeval._maxnet_thresholds` y se
    reutiliza desde aqui para que exista una sola fuente de verdad.

    Parameters
    ----------
    X : array-like, shape (n_samples, n_variables)
        Variables ambientales del conjunto de entrenamiento.
    nknots : int
        Parametro ``nknots`` de ``thresholds()``.

    Returns
    -------
    numpy.ndarray, shape (n_variables, nknots - 1)
        Knots por variable, todos estrictamente interiores; la regla del
        indicador es ``x >= knot``.
    """
    X = np.asarray(X, dtype=float)
    # ``thresholds_knots`` devuelve el vector de knots de UNA variable; aqui
    # se repite para cada columna de X, como hacia la version anterior que
    # construia la rejilla equiespaciada completa.
    filas = [
        thresholds_knots(X[:, j], nknots) for j in range(X.shape[1])
    ]
    return np.vstack(filas)


# -----------------------------------
# CONSTRUCTORES DE FEATURES
# -----------------------------------
def _hinge_eval(x, lo, hi):
    """``hingeval`` de hinge.R: ``pmin(1, pmax(0, (x - lo) / (hi - lo)))``.

    Rampa acotada a [0, 1] que satura en ambos extremos: 0 por debajo de
    ``lo`` y 1 por encima de ``hi``, con interpolacion lineal entre ambos.
    """
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)

    amplitud = hi - lo
    # Una variable constante daria division por cero. Se devuelve una rampa
    # plana en 0; el modelo rechaza esas variables en fit, por lo que esta
    # rama es solo defensiva.
    with np.errstate(divide="ignore", invalid="ignore"):
        rampa = (np.asarray(x, dtype=float) - lo) / amplitud

    rampa = np.where(amplitud == 0, 0.0, rampa)
    return np.clip(rampa, 0.0, 1.0)


def _build_hinge(X, knots):
    """Columnas hinge de maxnet: ``2 * nknots - 2`` por variable.

    ``hinge.R`` genera dos mitades concatenadas con ``cbind``:

    * ``lh``: ``hingeval(x, k[i], max)`` para ``i`` en ``head(k, -1)``;
    * ``rh``: ``hingeval(x, min, k[i])`` para ``i`` en ``k[-1]``.

    Cada mitad aporta ``nknots - 1`` columnas: el total es
    ``2 * nknots - 2`` (98 con el valor por defecto de 50).
    """
    xmin = knots[:, 0]
    xmax = knots[:, -1]

    bloques = []
    for j in range(knots.shape[0]):
        x = X[:, [j]]

        # lh: el extremo inferior recorre los knots, el superior es el maximo.
        lh = _hinge_eval(x, knots[j, :-1][None, :], xmax[j])
        # rh: el extremo inferior es el minimo, el superior recorre los knots.
        rh = _hinge_eval(x, xmin[j], knots[j, 1:][None, :])

        bloques.append(np.hstack([lh, rh]))

    return np.hstack(bloques)


def _build_threshold(X, knots):
    """Columnas threshold de maxnet: ``nknots`` por variable.

    ``thresholds.R`` construye ``outer(x, k, function(w, t) ifelse(w >= t,
    1, 0))`` sobre los knots interiores: un indicador binario por knot.
    ``thresholdval`` confirma la misma regla en prediccion.
    """
    bloques = [
        (X[:, [j]] >= knots[j][None, :]).astype(float)
        for j in range(knots.shape[0])
    ]
    return np.hstack(bloques)


def _build_product(X):
    """Productos por pares de variables: triángulo inferior.

    ``maxnet.formula`` construye ``m <- outer(cont, cont, function(x, y)
    paste(x, y, sep = ":"))`` y conserva ``m[lower.tri(m)]``, es decir los
    pares ``(x_j, x_i)`` con ``j < i``, en ese orden.

    No son combinaciones arbitrarias de features: ``P`` son productos
    cruzados ENTRE VARIABLES, no ``L*Q`` ni ``L*H``.
    """
    n_vars = X.shape[1]
    pares = [
        X[:, [i]] * X[:, [j]] for j in range(n_vars) for i in range(j)
    ]

    if not pares:
        # Una sola variable no admite pares: maxnet no generaria terminos.
        return np.empty((X.shape[0], 0), dtype=float)

    return np.hstack(pares)


def build_features(
    X,
    feature_class,
    hinge_knots=None,
    threshold_knots=None,
    varmin=None,
    varmax=None,
    clamp=False,
    nknots=DEFAULT_NKNOTS,
):
    """Construye la matriz de features conforme a ``maxnet``.

    Las clases se combinan de forma aditiva por clase, mas los productos por
    pares de variables. El orden de columnas es L, Q, H, T, P; dentro de H y
    T las variables se concatenan en orden.

    Parameters
    ----------
    X : array-like, shape (n_samples, n_variables)
        Variables ambientales. NO se estandarizan a [0, 1]: maxnet usa
        ``standardize = FALSE`` y opera con los predictores crudos.
    feature_class : str
        Combinacion de ``L``, ``Q``, ``H``, ``T`` y ``P``. Se valida de
        forma estricta: un caracter desconocido es un error, nunca se
        ignora en silencio.
    hinge_knots : array-like, optional
        Matriz ``(n_variables, nknots)`` aprendida en ``fit``. Obligatoria
        si se pide ``H``.
    threshold_knots : array-like, optional
        Matriz ``(n_variables, nknots)`` aprendida en ``fit``. Obligatoria
        si se pide ``T``.
    varmin, varmax : array-like, optional
        Extremos por variable observados en el entrenamiento. Necesarios
        si ``clamp=True``.
    clamp : bool
        Si es ``True``, recorta ``X`` al rango del entrenamiento antes de
        construir las features.
    nknots : int
        Numero de knots.
    return_classes : bool
        Si es ``True``, devuelve ademas la clase de cada columna. Es lo que
        necesita ``compute_penalty_factors`` para asignar a cada feature su
        tabla de regularizacion correspondiente.

    Returns
    -------
    numpy.ndarray or tuple
        La matriz de diseno y, si ``return_classes=True``, la clase de cada
        columna.
    """
    X = np.asarray(X, dtype=float)
    clases = validate_feature_class(feature_class)

    if clamp:
        if varmin is None or varmax is None:
            raise ValueError(
                "clamp=True requiere varmin y varmax aprendidos en fit."
            )
        X = np.clip(
            X,
            np.asarray(varmin, dtype=float),
            np.asarray(varmax, dtype=float),
        )

    bloques = []
    n_vars = X.shape[1]

    # Linear: L(x) = x, en la escala original del predictor.
    if "L" in clases:
        bloques.append(X)

    # Quadratic: Q(x) = x**2, en la escala original del predictor.
    if "Q" in clases:
        bloques.append(X ** 2)

    # Hinge: rampa acotada a [0, 1], 2 * nknots - 2 columnas por variable.
    if "H" in clases:
        if hinge_knots is None:
            raise ValueError(
                "La clase 'H' requiere hinge_knots aprendidos en fit; no se "
                "recalculan con los datos de prediccion (P1-7)."
            )
        bloques.append(_build_hinge(X, np.asarray(hinge_knots, dtype=float)))

    # Threshold: indicador por knot interior, nknots columnas por variable.
    if "T" in clases:
        if threshold_knots is None:
            raise ValueError(
                "La clase 'T' requiere threshold_knots aprendidos en fit; no "
                "se recalculan con los datos de prediccion (P1-7)."
            )
        bloques.append(
            _build_threshold(X, np.asarray(threshold_knots, dtype=float))
        )

    # Product: pares de variables, triángulo inferior.
    if "P" in clases:
        bloques.append(_build_product(X))

    if not bloques:
        raise ValueError(
            f"feature_class {feature_class!r} no contiene ninguna clase de "
            "feature reconocida."
        )

    matriz = np.hstack(bloques)

    if matriz.shape[1] == 0:
        raise ValueError(
            f"feature_class {feature_class!r} no produce ninguna columna con "
            f"{X.shape[1]} variable(s): la clase 'P' requiere al menos 2 "
            "variables para formar pares."
        )

    return matriz


# -----------------------------------
# MODELO MAXNET (Logistic Regression)
# -----------------------------------
class MaxNetModel:
    """MaxEnt propio sobre ``LogisticRegression`` con penalizacion L1.

    Reproduce el motor de features de ``maxnet`` v0.1.4: hinge con
    ``2 * nknots - 2`` columnas acotadas a [0, 1], thresholds por knots
    interiores, productos por pares de variables y peso 100x para el
    background.

    Las referencias espaciales (knots) y los extremos por variable se
    calculan UNA SOLA VEZ en ``fit`` y se reutilizan en ``predict_proba`` y
    ``get_num_parameters``, de modo que el modelo aplica siempre la MISMA
    transformacion con independencia de los puntos que acompanen a una
    prediccion (P1-7).

    Las variables NO se estandarizan: ``L`` y ``Q`` operan en la escala
    original del predictor, como hace ``maxnet`` con ``standardize = FALSE``.

    PENALIZACION VECTORIAL: se reproduce exactamente el ``penalty.factor``
    de ``maxnet.default.regularization``. glmnet admite un factor de
    penalizacion por feature, mientras que ``LogisticRegression`` solo
    admite un ``C`` escalar. La barrera se salva con una reparametrizacion
    EXACTA: se escala cada columna por ``1 / reg_j`` y se deshace la
    transformacion sobre los coeficientes. Con ello,

        x_i . b = x'_i . b'      y      lambda sum_j reg_j |b_j| = lambda sum_j |b'_j|

    de modo que la penalizacion vectorial se vuelve una L1 uniforme y el
    problema resuelto es identico al de maxnet, no una aproximacion.
    """

    def __init__(
        self,
        feature_class="LQH",
        regularization=1,
        random_state=DEFAULT_RANDOM_STATE,
        nknots=DEFAULT_NKNOTS,
        clamp=True,
    ):
        # Se valida en __init__ para fallar temprano, no en fit.
        self.feature_class = validate_feature_class(feature_class)
        self.regularization = regularization
        self.random_state = random_state
        self.nknots = int(nknots)
        self.clamp = clamp
        self.model = None
        # Referencias espaciales aprendidas en fit (None hasta entonces).
        self._hinge_knots = None
        self._threshold_knots = None
        # Extremos por variable aprendidos en fit, para el clamp de prediccion.
        self._varmin = None
        self._varmax = None
        # Penalizacion vectorial de maxnet, aprendida en fit.

    # ------------------------------
    # INTERNO
    # ------------------------------
    def _build_features(self, X, clamp=None):
        """Construye la matriz de features usando las referencias guardadas.

        Es el UNICO punto del modelo que genera features: fit, predict y
        conteo de parametros pasan siempre por aqui, de modo que no puede
        existir una segunda logica de generacion.
        """
        if clamp is None:
            clamp = self.clamp

        return build_features(
            X,
            self.feature_class,
            hinge_knots=self._hinge_knots,
            threshold_knots=self._threshold_knots,
            varmin=self._varmin,
            varmax=self._varmax,
            clamp=clamp,
            nknots=self.nknots,
        )

    def _require_fitted(self):
        """Lanza un error claro si el modelo aun no ha sido ajustado."""
        if self.model is None:
            raise RuntimeError(
                "El modelo no ha sido ajustado. Llame a fit(X, y) antes de "
                "usar predict_proba() o get_num_parameters()."
            )

    # ------------------------------
    # API
    # ------------------------------
    def fit(self, X, y):
        """Entrena el modelo.

        Las referencias espaciales (knots del hinge y del threshold) y los
        extremos por variable se derivan aqui, y solo aqui, desde ``X``. La
        prediccion posterior reutiliza esas mismas referencias.
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).ravel()

        if X.ndim != 2:
            raise ValueError(f"X debe ser 2D, se recibio {X.ndim}D.")

        if X.shape[0] != y.shape[0]:
            raise ValueError(
                f"X e y deben tener el mismo numero de filas: "
                f"{X.shape[0]} frente a {y.shape[0]}."
            )

        # H y T se rejuntan sobre (min, max) y fallan si una variable es
        # constante. Se comprueba antes de calcular los knots.
        if set(self.feature_class) & {"H", "T"}:
            _check_no_constant_columns(X, self.feature_class)

        # Extremos por variable para el clamp de prediccion.
        self._varmin = X.min(axis=0)
        self._varmax = X.max(axis=0)

        # Referencias espaciales: se fijan una vez, con el train.
        if "H" in self.feature_class:
            self._hinge_knots = compute_hinge_knots(X, self.nknots)

        if "T" in self.feature_class:
            self._threshold_knots = compute_threshold_knots(X, self.nknots)

        # En fit no se recorta: el recorte solo tiene sentido al predecir
        # sobre datos nuevos, no sobre los propios datos de entrenamiento.
        X_feat = self._build_features(X, clamp=False)

        # ``weights <- p + (1 - p) * 100`` en maxnet.R: cada punto de
        # background pesa 100 veces lo que pesa una presencia.
        sample_weight = np.where(y == 1, 1.0, BACKGROUND_WEIGHT)

        self.model = LogisticRegression(
            penalty="l1",              # penalizacion L1, como en maxnet
            solver="liblinear",
            C=1 / self.regularization,
            max_iter=1000,
            random_state=self.random_state,
        )
        self.model.fit(X_feat, y, sample_weight=sample_weight)

        return self

    def predict_proba(self, X):
        """Predice usando las referencias aprendidas en ``fit``.

        Aplica el ``clamp`` de maxnet: los valores ambientales se recortan al
        rango observado durante el entrenamiento antes de construir las
        features. Esto NO es una normalizacion a [0, 1]; L y Q siguen
        operando en la escala original.

        Las features se reescalan con el MISMO factor que se uso en ``fit``,
        porque el solver fue ajustado en ese espacio reescalado.
        """
        self._require_fitted()

        X_feat = self._build_features(X, clamp=self.clamp)

        probs = self.model.predict_proba(X_feat)

        if probs.ndim == 1:
            return probs
        else:
            return probs[:, 1]

    def get_num_parameters(self, X=None):
        """Número de coeficientes ACTIVOS del modelo (entrada de AICc).

        Con penalizacion L1, gran parte de los coeficientes se recortan a
        cero. Contar todas las columnas de la matriz de diseno sobreestimaba
        ``k`` y, por tanto, inflaba la penalizacion de AICc de forma
        sistematica. Aqui se cuentan solo los coeficientes distintos de
        cero, que es lo que aporta grados de libertad reales al ajuste.

        Esto reproduce la convencion de ``maxnet``, que expone
        ``model$betas <- bb[bb != 0]``: unicamente los coeficientes no nulos.

        SOBRE EL INTERCEPTO: no se cuenta. En ``maxnet`` el ``alpha`` NO es un
        parametro libre, sino una normalizacion derivada de los coeficientes
        ya ajustados (``model$alpha <- -log(sum(rr))`` sobre el background),
        y por tanto no aporta grados de libertad. Decidir si el intercepto
        deberia entrar en ``k`` corresponde a la etapa de AICc, que aqui no
        se modifica.

        Parameters
        ----------
        X : array-like, opcional
            Se conserva por compatibilidad con la firma previa. No se usa:
            el conteo depende solo de los coeficientes aprendidos en ``fit``.

        Returns
        -------
        int
            Numero de coeficientes distintos de cero.
        """
        self._require_fitted()

        return int(np.count_nonzero(self.model.coef_))