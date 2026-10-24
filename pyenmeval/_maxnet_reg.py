"""
Replica exacta de ``maxnet.default.regularization`` de ``maxnet`` v0.1.4.

FUENTE
------
``maxnet.default.regularization.R`` (verbatim). MaxNet lo invoca en
``maxnet.R`` L17 como ``reg <- regfun(p, mm) * regmult``, y su salida es el
``penalty.factor`` que glmnet renormaliza.

ORDEN EN R
----------
.. code:: r

    mm <- m[p==1,]                 # solo las filas de PRESENCIA
    np <- nrow(mm)
    lqpreg <- lregtable
    if (sum(isquadratic(colnames(mm)))) lqpreg <- qregtable
    if (sum(isproduct(colnames(mm))))   lqpreg <- pregtable
    classregularization <- sapply(colnames(mm), function(n) {
       t <- regtable(n, lqpreg)
       approx(t[[1]], t[[2]], np, rule=2)$y
    }) / sqrt(np)
    hmindev <- ...                 # solo columnas hinge
    tmindev <- ...                 # columnas threshold degeneradas
    pmax(0.001 * (max - min), hmindev, tmindev, sd(mm[,i]) * classregularization)

TRES detalles que no pueden simplificarse:

* ``mm <- m[p==1,]``: ``sd`` y ``np`` se calculan sobre las PRESENCIAS, no
  sobre todo el conjunto. Como el background pesa 100x, usar todas las filas
  daria una ``sd`` distinta.
* ``approx(..., rule=2)`` es interpolacion lineal con extrapolacion
  CONSTANTE: por encima del ultimo punto devuelve el ultimo valor.
* ``maxnet.R`` aplica ``maxnet.default.regularization``, que YA divide por
  ``sqrt(np)``; ``regmult`` se multiplica despues.
"""

import numpy as np

__all__ = ["compute_penalty_factors", "TABLAS_REG", "aproximar_rule2"]

#: ``lregtable`` de maxnet.default.regularization.R.
TABLAS_REG = {
    "L": (np.array([0.0, 10.0, 30.0, 100.0]),
          np.array([1.0, 1.0, 0.2, 0.05])),
    "Q": (np.array([0.0, 10.0, 17.0, 30.0, 100.0]),
          np.array([1.3, 0.8, 0.5, 0.25, 0.05])),
    "P": (np.array([0.0, 10.0, 17.0, 30.0, 100.0]),
          np.array([2.6, 1.6, 0.9, 0.55, 0.05])),
}

#: Tablas propias de hinge y threshold (regtable de la funcion interna).
TABLAS_HINGE = (np.array([0.0, 1.0]), np.array([1.0, 0.5]))
TABLAS_THRESHOLD = (np.array([0.0, 100.0]), np.array([2.0, 1.0]))


def aproximar_rule2(x, y, np_):
    """``approx(t[[1]], t[[2]], np_, rule=2)$y`` de R.

    Interpolacion lineal dentro del rango y CONSTANTE fuera de el (``rule=2``
    conserva el valor del extremo). Para ``np_`` por debajo del primer punto
    devuelve el primer valor, no cero.
    """
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    return float(np.interp(np_, x, y))


def _clase_por_defecto(feature_class, n_vars, hay_productos):
    """Devuelve la clave de ``lqpreg`` segun el orden de R.

    En R la asignacion es SECUENCIAL: ``qregtable`` solo se usa si hay
    columnas cuadraticas, y ``pregtable`` pisa a la anterior si ademas hay
    productos. Por eso ``P`` tiene prioridad sobre ``Q``.
    """
    if hay_productos:
        return "P"
    if "Q" in feature_class:
        return "Q"
    return "L"


def _etiquetar_columnas(mm, feature_class, nknots, n_vars):
    """Etiquetas de clase por columna, derivadas de la FORMA de ``mm``.

    No se pasa por nombres (como hace R) sino por posicion, que es
    equivalente porque ``build_features`` concatena los bloques en orden fijo.
    """
    clases = []
    if "L" in feature_class:
        clases += ["L"] * n_vars
    if "Q" in feature_class:
        clases += ["Q"] * n_vars
    if "H" in feature_class:
        clases += ["H"] * (n_vars * (2 * nknots - 2))
    if "T" in feature_class:
        clases += ["T"] * (n_vars * nknots)
    if "P" in feature_class:
        clases += ["P"] * (n_vars * (n_vars - 1) // 2)

    if len(clases) != mm.shape[1]:
        raise ValueError(
            f"Se etiquetaron {len(clases)} columnas pero mm tiene "
            f"{mm.shape[1]}. Las clases de feature y mm no son coherentes."
        )
    return clases



def compute_penalty_factors(mm, p, feature_class="L", n_vars=1, nknots=50):
    """``penalty.factor`` de ``maxnet.default.regularization`` (maxnet.R L17).

    Parameters
    ----------
    mm : ndarray, shape (n_total, n_features)
        Matriz de diseno YA extendida por ``addsamplestobackground``.
    p : ndarray, shape (n_total,)
        1 para presencia, 0 para background.
    feature_class : str
        Clases pedidas, para elegir ``lregtable``/``qregtable``/``pregtable``.
    n_vars : int
        Numero de variables ambientales.
    nknots : int
        ``nknots`` usado al construir ``mm``.

    Returns
    -------
    ndarray, shape (n_features,)
    """
    mm = np.asarray(mm, dtype=float)
    p = np.asarray(p, dtype=float).ravel()

    # ``mm <- m[p==1,]``: TODA la regularizacion se calcula sobre presencias.
    mm_pres = mm[p == 1]
    np_ = mm_pres.shape[0]
    if np_ == 0:
        raise ValueError("Se requiere al menos una presencia para regularizar.")
    sqrt_np = np.sqrt(np_)

    clases = _etiquetar_columnas(mm, feature_class, nknots, n_vars)
    clave = _clase_por_defecto(feature_class, n_vars, "P" in clases)
    xs, ys = TABLAS_REG[clave]

    classreg = np.empty(mm.shape[1], dtype=float)
    hmindev = np.zeros(mm.shape[1], dtype=float)
    tmindev = np.zeros(mm.shape[1], dtype=float)

    col_sd = (mm_pres.std(axis=0, ddof=1) if mm_pres.shape[0] > 1
              else np.zeros(mm.shape[1]))
    col_min = mm.min(axis=0)
    col_max = mm.max(axis=0)

    for i, clase in enumerate(clases):
        if clase == "H":
            x, y = TABLAS_HINGE
        elif clase == "T":
            x, y = TABLAS_THRESHOLD
        else:
            x, y = xs, ys

        classreg[i] = aproximar_rule2(x, y, np_) / sqrt_np

        if clase == "H":
            # hmindev: std*.5/sqrt(np), con std = max(sd, 1/sqrt(np)).
            std = max(float(col_sd[i]), 1.0 / sqrt_np)
            hmindev[i] = std * 0.5 / sqrt_np

        if clase == "T":
            # tmindev: 1 si la columna threshold es degenerada. En R el
            # predicado es ``sum(mm[,i])==0 || sum(mm[,i])==nrow(mm)``, donde
            # ``mm`` YA fue reasignado a ``m[p==1,]``: tanto la suma como el
            # umbral se calculan sobre PRESENCIAS, no sobre todo el conjunto.
            s = float(mm_pres[:, i].sum())
            if s == 0 or s == np_:
                tmindev[i] = 1.0

    base_rango = 0.001 * (col_max - col_min)
    base_sd = col_sd * classreg

    return np.maximum.reduce([base_rango, hmindev, tmindev, base_sd])
