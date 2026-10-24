"""
Reconstruccion aislada de ``predict.maxnet`` de ``maxnet`` v0.1.4.

Modulo de trabajo: NO esta conectado a ``MaxNetModel``.

FUENTE
------
``predict.maxnet.R`` (verbatim, lineas 5-27):

.. code:: r

    if (clamp) {
       for (v in intersect(names(object$varmax), names(newdata))) {
          newdata[,v] <- pmin(pmax(newdata[,v], object$varmin[v]), object$varmax[v])
       }
    }
    mm <- model.matrix(f, data.frame(newdata))
    if (clamp) mm <- t(pmin(pmax(t(mm), object$featuremins[names(object$betas)]),
                  object$featuremaxs[names(object$betas)]))
    link <- (mm %*% object$betas) + object$alpha
    type <- match.arg(type)
    if (type=="link")        return(link)
    if (type=="exponential") return(exp(link))
    if (type=="cloglog")     return(1-exp(0-exp(object$entropy+link)))
    if (type=="logistic")    return(1/(1+exp(-object$entropy-link)))

FORMULAS
--------
.. code::

    link        = X beta + alpha
    exponential = exp(link)
    cloglog     = 1 - exp(-exp(entropy + link))
    logistic    = 1 / (1 + exp(-entropy - link))

DERIVACION DE alpha Y entropy (maxnet.R L30-34)
------------------------------------------------
MaxNet fija ``model$alpha <- 0`` ANTES de la llamada y lo recalcula:

.. code:: r

    model$alpha <- 0
    rr <- predict.maxnet(model, data[p==0,,drop=FALSE], type="exponent", clamp=F)
    raw <- rr / sum(rr)
    model$entropy <- -sum(raw * log(raw))
    model$alpha <- -log(sum(rr))

Con ``alpha = 0`` en esa llamada, ``rr = exp(X_bg beta)`` y por tanto

.. code::

    alpha   = -log( sum_bg exp(X_bg beta) )
    raw_i   = exp(X_bg beta)_i / sum_bg exp(X_bg beta)
    entropy = - sum_i raw_i log(raw_i)

``alpha`` es una normalizacion de background y **no** coincide con el
intercepto ``a0`` que glmnet estima: no deben confundirse.

Este modulo no depende de Java ni de ``maxent_wrapper``.
"""

import numpy as np

__all__ = ["ModeloMaxNetPredict", "calcular_alpha_entropy", "predict_maxnet",
           "indices_activos"]

TIPOS = ("link", "exponential", "cloglog", "logistic")


def indices_activos(beta):
    """Indices de las columnas con coeficiente NO NULO.

    ``maxnet.R`` L29 expone ``model$betas <- bb[bb != 0]``: un vector con los
    coeficientes no nulos y sus NOMBRES. Como ``predict.maxnet`` indexa la
    matriz de diseno por esos nombres (``object$featuremins[names(
    object$betas)]``), conservar los indices es imprescindible: sin ellos no
    se puede distinguir "coeficiente nulo" de "columna recortada a su minimo".

    Parameters
    ----------
    beta : array-like, shape (n_features,)

    Returns
    -------
    ndarray, shape (n_activos,)
        Indices, en orden creciente, de los coeficientes distintos de cero.
    """
    beta = np.asarray(beta, dtype=float).ravel()
    return np.flatnonzero(beta != 0.0)


def _recortar_activo(beta, activo):
    """Aplica ``beta[bb != 0]`` junto con sus indices de columna."""
    beta = np.asarray(beta, dtype=float).ravel()
    activo = np.asarray(activo, dtype=int).ravel()
    return beta[activo], activo


def _sigmoide(x):
    x = np.clip(np.asarray(x, dtype=float), -500.0, 500.0)
    return 1.0 / (1.0 + np.exp(-x))


def calcular_alpha_entropy(X_background, beta, varmin=None, varmax=None,
                           featuremin=None, featuremax=None, clamp=False,
                           indices=None):
    """Replica de ``maxnet.R`` L30-34.

    ``clamp`` por defecto es ``False`` porque ``maxnet.R`` L31 invoca
    ``predict.maxnet(model, data[p==0,], type="exponent", clamp=F)`` al derivar
    ``alpha``: las features NO se recortan en esa llamada. Aplicar aqui el
    recorte de ``predict.maxnet.R`` L15-16 daria un ``alpha`` distinto.

    Parameters
    ----------
    X_background : array-like, shape (n_background, n_features)
        Filas del background, es decir ``data[p==0,]``.
    beta : array-like, shape (n_activos,)
        Coeficientes NO nulos, en el orden de ``object$betas``.
    indices : array-like, optional
        Columnas reales de ``X_background`` de donde sale ``beta``. Si no se
        aportan, se toman las primeras ``len(beta)``.
    varmin, varmax : array-like, optional
        Extremos por variable para el clamp previo.
    featuremin, featuremax : array-like, optional
        Extremos por feature para el clamp de la matriz de diseno.

    Returns
    -------
    (alpha, entropy)
    """
    Xb = np.asarray(X_background, dtype=float)
    beta = np.asarray(beta, dtype=float).ravel()

    if indices is None:
        indices = np.arange(beta.size)
    indices = np.asarray(indices, dtype=int).ravel()
    if indices.size != beta.size:
        raise ValueError(
            f"indices tiene {indices.size} entradas y beta {beta.size} "
            "coeficientes; deben corresponder 1 a 1."
        )
    if beta.size > Xb.shape[1]:
        raise ValueError(
            f"beta tiene {beta.size} coeficientes y Xb {Xb.shape[1]} columnas."
        )

    # Seleccion por indice: es lo que hace R al indexar por nombres.
    Xb = Xb[:, indices]

    if clamp and varmin is not None and varmax is not None:
        Xb = np.clip(Xb, np.asarray(varmin, dtype=float)[indices],
                     np.asarray(varmax, dtype=float)[indices])

    mm = Xb
    if clamp and featuremin is not None and featuremax is not None:
        mm = np.clip(mm, np.asarray(featuremin, dtype=float)[indices],
                     np.asarray(featuremax, dtype=float)[indices])

    # alpha = 0 en esta llamada, luego link = mm %*% betas
    rr = np.exp(mm @ beta)
    total = float(rr.sum())
    alpha = float(-np.log(total))
    raw = rr / total
    entropy = float(-np.sum(raw * np.log(raw)))
    return alpha, entropy


class ModeloMaxNetPredict:
    """Estado de prediccion equivalente a un objeto ``maxnet``.

    Attributes
    ----------
    beta : ndarray
        Coeficientes NO nulos, en el orden de las features de la matriz.
    indices : ndarray, optional
        Columnas de la matriz de diseno de donde sale ``beta``. Se conserva de
        forma explicita para reproducir ``object$featuremins[names(
        object$betas)]`` de ``predict.maxnet.R``: sin el, no se puede recortar
        cada feature activa a SU propio rango de entrenamiento.
    a0 : float
        Intercepto ``a0`` que devuelve glmnet. Se conserva solo como
        referencia: ``predict.maxnet`` usa ``alpha``, que es distinto.
    alpha : float
        Normalizacion de background, ``-log(sum(exp(X_bg beta)))``.
    entropy : float
        Entropia de la distribucion ``raw`` sobre el background.
    varmin, varmax : ndarray, optional
    featuremin, featuremax : ndarray, optional
    """

    def __init__(self, beta, alpha, entropy, a0=0.0, varmin=None, varmax=None,
                 featuremin=None, featuremax=None, indices=None):
        self.beta = np.asarray(beta, dtype=float).ravel()
        self.alpha = float(alpha)
        self.entropy = float(entropy)
        self.a0 = float(a0)
        # Indices de columna de ``beta`` dentro de la matriz de diseno.
        # Si no se aportan, se toman las primeras ``len(beta)`` columnas, que
        # es el caso en que el llamante ya entrego la matriz recortada.
        if indices is None:
            indices = np.arange(self.beta.size)
        self.indices = np.asarray(indices, dtype=int).ravel()
        if self.indices.size != self.beta.size:
            raise ValueError(
                f"indices tiene {self.indices.size} entradas y beta "
                f"{self.beta.size} coeficientes; deben corresponder 1 a 1."
            )
        self.varmin = None if varmin is None else np.asarray(varmin, float)
        self.varmax = None if varmax is None else np.asarray(varmax, float)
        self.featuremin = (None if featuremin is None
                           else np.asarray(featuremin, float))
        self.featuremax = (None if featuremax is None
                           else np.asarray(featuremax, float))

    @property
    def n_activos(self):
        """Numero de coeficientes no nulos: el ``k`` que usa ``maxnet``."""
        return int(self.beta.size)

    def _matriz_activa(self, X, clamp=True):
        """Matriz de diseno recortada a las columnas ACTIVAS y clampada.

        Replica ``predict.maxnet.R`` L18-19:

        .. code:: r

            if (clamp) mm <- t(pmin(pmax(t(mm),
                              object$featuremins[names(object$betas)]),
                              object$featuremaxs[names(object$betas)]))

        El clamp de features se hace DESPUES de seleccionar las activas, y
        los limites son los de esas columnas concretas.
        """
        Xa = np.asarray(X, dtype=float)
        # Seleccion por indice: es lo que hace R al indexar por nombres.
        mm = Xa[:, self.indices]
        if clamp and self.featuremin is not None and self.featuremax is not None:
            mm = np.clip(mm, self.featuremin[self.indices],
                         self.featuremax[self.indices])
        return mm

    def link(self, X, clamp=True):
        """``link = mm beta + alpha`` (predict.maxnet.R L22).

        El clamp de ``predict.maxnet.R`` ocurre en DOS pasos y en este orden:

        1. ``newdata[,v] <- pmin(pmax(newdata[,v], varmin[v]), varmax[v])``
           -- recorte por VARIABLE (predict.maxnet.R L11).
        2. ``mm <- pmin(pmax(mm, featuremins[names(betas)]), featuremaxs[...])``
           -- recorte por FEATURE activa (predict.maxnet.R L18-19).
        """
        Xa = np.asarray(X, dtype=float)
        # OJO: aqui ``Xa`` es la MATRIZ DE DISENO, no las variables crudas.
        # Los limites ``varmin``/``varmax`` son por variable y ya se aplicaron
        # en ``predict.maxnet.R`` L5-9, antes de construir la matriz; aqui solo
        # corresponde el clamp por FEATURE activa (L15-16).
        mm = self._matriz_activa(Xa, clamp=clamp)
        return mm @ self.beta + self.alpha

    def predict(self, X, type="link", clamp=True):
        """Replica las cuatro salidas de ``predict.maxnet``."""
        if type not in TIPOS:
            raise ValueError(f"type debe ser uno de {TIPOS}, se recibio {type!r}.")
        link = self.link(X, clamp=clamp)
        if type == "link":
            return link
        if type == "exponential":
            return np.exp(link)
        if type == "cloglog":
            # predict.maxnet.R L26: 1-exp(0-exp(entropy+link))
            return 1.0 - np.exp(-np.exp(self.entropy + link))
        # predict.maxnet.R L27: 1/(1+exp(-object$entropy-link))
        # El - precede a AMBOS terminos: -(entropy) - link, no -(entropy-link).
        return 1.0 / (1.0 + np.exp(-self.entropy - link))


def predict_maxnet(model, X, type="link", clamp=True):
    """Atajo funcional equivalente a ``predict.maxnet(model, newdata, ...)``."""
    return model.predict(X, type=type, clamp=clamp)
