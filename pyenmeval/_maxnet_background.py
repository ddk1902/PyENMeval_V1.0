"""
Reconstruccion aislada de ``addsamplestobackground`` de ``maxnet`` v0.1.4.

Módulo de trabajo: NO está conectado a ``MaxNetModel``. Su propósito es
construir exactamente los mismos ``(X, p, weights)`` que MaxNet entrega a
``glmnet``, para ambos valores del argumento.

FUENTE
------
``maxnet.R`` líneas 8-15 (verbatim):

.. code:: r

    if (addsamplestobackground) {
        pdata <- data[p==1,]
        ndata <- data[p==0,]
        toadd <- apply(pdata, 1, function(rr) !any(apply(ndata, 1, function(r) identical(r, rr))))
        p <- c(p, rep(0, sum(toadd)))
        data <- rbind(data, pdata[toadd,])
    }

CONSECUENCIAS MATEMATICAS
-------------------------
* Las filas añadidas se marcan con ``p = 0``: son BACKGROUND añadido.
* ``sum(p)`` **no cambia**; sigue siendo el número de presencias original.
* ``weights = p + (1-p)*100`` asigna peso **100** a cada fila añadida, de
  modo que ``sum(weights)`` **sí** aumenta en ``100 * sum(toadd)``.
* Como ``lambda = 10^s * mean(reg) * sum(p) / sum(weights)``, el factor
  ``sum(p)/sum(weights)`` cambia y con él toda la trayectoria de lambda.
* La deduplicación es **exacta por fila** (``identical``), no espacial.

Este módulo no depende de Java ni de ``maxent_wrapper``.
"""

import numpy as np

__all__ = ["PreparacionMaxNet", "preparar_maxnet", "BACKGROUND_WEIGHT_MAXNET"]

#: Peso del background en ``weights = p + (1-p)*100`` (maxnet.R L18).
BACKGROUND_WEIGHT_MAXNET = 100.0


class PreparacionMaxNet:
    """Estructuras ``(X, p, weights)`` tal como MaxNet las entrega a glmnet.

    Attributes
    ----------
    X : ndarray, shape (n_total, n_variables)
        Matriz de predictores, con las filas añadidas **al final**.
    p : ndarray, shape (n_total,)
        1 para presencia original, 0 para background (original o añadido).
    weights : ndarray, shape (n_total,)
        ``p + (1-p) * 100``.
    n_pres, n_background, n_total, n_anadidas : int
    varmin, varmax : ndarray, shape (n_variables,)
        Extremos por variable, usados por ``predict.maxnet`` para el clamp.
    feature_source : ndarray
        ``True`` si la fila proviene de una presencia original.
    """

    def __init__(self, X, p, weights, n_anadidas, varmin, varmax,
                 feature_source):
        self.X = X
        self.p = p
        self.weights = weights
        self.n_pres = int(np.count_nonzero(p == 1))
        self.n_background = int(np.count_nonzero(p == 0))
        self.n_anadidas = int(n_anadidas)
        self.n_total = int(p.size)
        self.varmin = varmin
        self.varmax = varmax
        self.feature_source = feature_source

    @property
    def sum_p(self):
        """``sum(p)``: no cambia con ``addsamplestobackground``."""
        return float(np.sum(self.p))

    @property
    def sum_weights(self):
        """``sum(weights)``: aumenta 100 por fila añadida."""
        return float(np.sum(self.weights))

    def __repr__(self):  # pragma: no cover
        return (
            f"PreparacionMaxNet(n_total={self.n_total}, "
            f"n_pres={self.n_pres}, n_background={self.n_background}, "
            f"n_anadidas={self.n_anadidas}, sum_weights={self.sum_weights})"
        )


def _indices_a_anadir(X, p):
    """Réplica exacta de ``toadd`` en maxnet.R L12.

    Una presencia se añade si **no** es ``identical`` a ninguna fila de
    background. R ``identical`` es exacto (no tolerante a punto flotante),
    por lo que aquí se comparan los valores float directamente.
    """
    presencias = np.flatnonzero(p == 1)
    background = X[p == 0]
    anadidas = []
    for i in presencias:
        if background.shape[0] == 0:
            anadidas.append(i)
            continue
        coincide = np.any(np.all(background == X[i], axis=1))
        if not coincide:
            anadidas.append(i)
    return np.asarray(anadidas, dtype=int)


def preparar_maxnet(X, p, addsamplestobackground=True):
    """Construye ``(X, p, weights)`` igual que ``maxnet()``.

    Parameters
    ----------
    X : array-like, shape (n_observaciones, n_variables)
        Predictores. Solo se usan las filas; no se modifican.
    p : array-like, shape (n_observaciones,)
        1 para presencia, 0 para background.
    addsamplestobackground : bool
        Si es ``True``, replica ``addsamplestobackground=TRUE``.

    Returns
    -------
    PreparacionMaxNet
    """
    X = np.asarray(X, dtype=float)
    p = np.asarray(p, dtype=float).ravel()

    if X.ndim != 2:
        raise ValueError(f"X debe ser 2D, se recibio {X.ndim}D.")
    if p.size != X.shape[0]:
        raise ValueError(
            f"X tiene {X.shape[0]} filas y p tiene {p.size} elementos."
        )
    if not np.all(np.isin(p, (0.0, 1.0))):
        raise ValueError("p solo puede contener 0 y 1.")

    varmin = X.min(axis=0)
    varmax = X.max(axis=0)

    anadidas = (_indices_a_anadir(X, p) if addsamplestobackground
                else np.zeros(0, dtype=int))

    if anadidas.size == 0:
        weights = p + (1.0 - p) * BACKGROUND_WEIGHT_MAXNET
        origen = np.ones(p.size, dtype=bool)
        return PreparacionMaxNet(
            X=X, p=p.copy(), weights=weights, n_anadidas=0,
            varmin=varmin, varmax=varmax, feature_source=origen,
        )

    # p <- c(p, rep(0, sum(toadd)))        (maxnet.R L13)
    p_nuevo = np.concatenate([p, np.zeros(anadidas.size)])
    # data <- rbind(data, pdata[toadd,])   (maxnet.R L14): filas al final
    X_nuevo = np.vstack([X, X[anadidas]])

    weights = p_nuevo + (1.0 - p_nuevo) * BACKGROUND_WEIGHT_MAXNET
    origen = np.concatenate([
        np.ones(p.size, dtype=bool), np.zeros(anadidas.size, dtype=bool)
    ])

    return PreparacionMaxNet(
        X=X_nuevo, p=p_nuevo, weights=weights,
        n_anadidas=anadidas.size, varmin=varmin, varmax=varmax,
        feature_source=origen,
    )
