"""
Reproduccion exacta de ``thresholds()`` de ``maxnet`` v0.1.4.

CAUSA RAIZ DE LA DISCREPANCIA 49 vs 50
---------------------------------------
El codigo fuente de ``thresholds.R`` dice:

.. code:: r

    k <- seq(min, max, length = nknots + 2)[2:nknots + 1]

En R, ``:`` tiene MAS precedencia que ``+``, asi que ``2:nknots + 1`` NO es
``2:(nknots + 1)`` sino ``(2:nknots) + 1``, que vale

.. code::

    3, 4, ..., nknots+1          ->   nknots - 1 elementos

Es decir: el autor quiso descartar el minimo y el maximo y quedarse con los
``nknots`` knots interiores, pero por la precedencia se queda con ``nknots-1``
y ademas pierde el knot interior MAS BAJO (``seq(...)[2]``).

Verificado en R 4.4.2 con ``maxnet`` 0.1.4:

* ``thresholds(x, 50)`` devuelve SIEMPRE 49 columnas, no 50;
* con ``k = seq(...)[(2:nknots)+1]``, ``identical(th, outer(...)) == TRUE``;
* la regla es independiente del numero de observaciones, de duplicados, de
  valores extremos, del signo y de la magnitud.

El numero real de columnas es ``nknots - 1``, NO ``nknots``.

Lo que este modulo NO hace
--------------------------
No "corrige" el comportamiento de MaxNet: lo reproduce. Un motor que pretenda
ser equivalente a ``maxnet`` debe producir ``nknots - 1`` columnas de
threshold, porque es lo que hace el paquete de referencia.

``hinge()`` NO sufre este problema: usa ``head(k, -1)`` y ``k[-1]``, sin
ambiguedad de precedencia, y produce ``2 * nknots - 2`` columnas.
"""

import numpy as np

__all__ = ["thresholds_knots", "thresholds", "thresholdval", "n_columnas_thresholds"]

#: ``nknots`` por defecto en ``thresholds()`` de maxnet v0.1.4.
DEFAULT_NKNOTS = 50


def thresholds_knots(x, nknots=DEFAULT_NKNOTS):
    """Knots realmente usados por ``thresholds()``, con el bug de R incluido.

    Reproduce ``seq(min, max, length = nknots + 2)[2:nknots + 1]`` CON la
    precedencia de operadores de R, es decir ``[(2:nknots) + 1]``.

    Parameters
    ----------
    x : array-like
        Vector de la variable ambiental.
    nknots : int

    Returns
    -------
    ndarray, shape (nknots - 1,)
    """
    x = np.asarray(x, dtype=float).ravel()
    if x.size == 0:
        raise ValueError("x no puede estar vacio.")
    nknots = int(nknots)
    if nknots < 2:
        raise ValueError(f"nknots debe ser >= 2, se recibio {nknots}.")

    completo = np.linspace(x.min(), x.max(), nknots + 2)

    # R: k <- seq(min, max, length = nknots + 2)[2:nknots + 1]
    #
    # Por precedencia, ``2:nknots + 1`` se evalua como ``(2:nknots) + 1``.
    # ``2:nknots`` produce los VALORES 2, 3, ..., nknots (indices 1-based).
    # Sumando 1 quedan los indices 1-based 3, 4, ..., nknots+1, es decir
    # ``nknots - 1`` knots: el knot de indice 2 se pierde.
    #
    # Para pasar a indices 0-based de numpy se resta 1:
    #   1-based 3..nknots+1  ->  0-based 2..nknots
    indices = np.arange(2, nknots + 1)
    return completo[indices]


def n_columnas_thresholds(nknots=DEFAULT_NKNOTS):
    """Columnas que produce ``thresholds()``: ``nknots - 1``."""
    return int(nknots) - 1


def thresholds(x, nknots=DEFAULT_NKNOTS):
    """Matriz de umbrales de ``maxnet`` v0.1.4, con su numero real de columnas.

    Equivalente a

    .. code:: r

        k <- seq(min, max, length = nknots + 2)[2:nknots + 1]
        f <- outer(x, k, function(w, t) ifelse(w >= t, 1, 0))
        colnames(f) <- paste("", k, sep = ":")

    pero en el orden de R: ``f[i, j] = 1 si x[i] >= k[j]``.

    Parameters
    ----------
    x : array-like, shape (n,)
    nknots : int

    Returns
    -------
    ndarray, shape (n, nknots - 1)
    """
    x = np.asarray(x, dtype=float).ravel()
    k = thresholds_knots(x, nknots)
    # ifelse(w >= t, 1, 0)  ->  indicador, comparacion "mayor o igual".
    return (x[:, None] >= k[None, :]).astype(float)


def thresholdval(x, knot):
    """``thresholdval()`` de maxnet: ``ifelse(x >= knot, 1, 0)``."""
    x = np.asarray(x, dtype=float)
    knot = np.asarray(knot, dtype=float)
    return np.where(x >= knot, 1.0, 0.0)
