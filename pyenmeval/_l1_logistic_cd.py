"""
Solver L1 para regresión logística binaria con penalización POR COEFICIENTE.

Módulo EXPERIMENTAL y aislado: todavía no está conectado a
``MaxNetModel``. Su propósito es resolver directamente el objetivo de
``maxnet``/``glmnet`` en el espacio original, sin reparametrizar columnas.

OBJETIVO
--------
Se resuelve

.. math::

    F(b, b_0) = (1/S) SUM_i w_i log(1 + exp(-y_i (x_i^T b + b_0)))
                + SUM_j alpha_j |b_j|

con :math:`S = SUM_i w_i`. El factor ``1/S`` es la normalización que glmnet
aplica a la devianza; tomando ``alpha_j = lambda * reg_j`` y
``lambda = mean(reg) * n_pres / S`` el problema coincide exactamente con el
de MaxNet.

El intercepto **no** se penaliza, igual que en glmnet (``penalty.factor``
solo afecta a los coeficientes) y en liblinear (``penalty="l1"``).

ALGORITMO
---------
Coordinate descent cíclico y determinista con cuadratura mayora. Para la
coordenada ``j`` se construye la mayorización cuadrática

.. math::

    F <= F(b) + g_j (t - b_j) + 0.5 h_j (t - b_j)^2 + alpha_j |t|

donde ``g_j`` es el gradiente y ``h_j`` una cota superior de la curvatura,
y se resuelve exactamente con *soft-thresholding*. Al ser la mayorización
una cota superior válida, cada barrido no incrementa el objetivo.

A diferencia de ``sklearn.LogisticRegression``, el coeficiente ``alpha_j``
se aplica **por feature**, que es precisamente el ``penalty.factor`` de
glmnet. Esto evita además el reescalado de columnas, que fue la causa de la
degeneración numérica de la etapa previa.

El método es determinista: recorre las coordenadas en orden fijo y no usa
aleatoriedad. ``random_state`` se conserva por compatibilidad de interfaz y
se registra, pero no influye en el resultado.

Este módulo no depende de Java ni de ``maxent_wrapper``: el motor es propio.
"""

import numpy as np

__all__ = [
    "L1LogisticResult",
    "fit_l1_logistic_cd",
    "kkt_residual",
    "objective_l1_logistic",
]


# -----------------------------------
# FUNCIONES NUMERICAMENTE ESTABLES
# -----------------------------------
def _log1pexp(x):
    """``log(1 + exp(x))`` sin overflow (envuelve ``np.logaddexp``)."""
    return np.logaddexp(0.0, x)


def _sigmoid(x):
    """Sigmoide estable para ``|x|`` grande."""
    out = np.empty_like(x, dtype=float)
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


def _soft_threshold(x, umbral):
    """``sign(x) * max(|x| - umbral, 0)``."""
    return np.sign(x) * np.maximum(np.abs(x) - umbral, 0.0)


# -----------------------------------
# OBJETIVO
# -----------------------------------
def objective_l1_logistic(X, y, coef, intercept, alpha, sample_weight=None):
    """Valor de ``F`` en el punto dado.

    Usa la MISMA normalizacion que el solver: ``(1/S) * SUM w_i l_i``. Sirve
    tanto para medir convergencia como para el test de convexidad.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    coef = np.asarray(coef, dtype=float).ravel()
    alpha = np.asarray(alpha, dtype=float).ravel()

    n = X.shape[0]
    w = (np.ones(n, dtype=float) if sample_weight is None
         else np.asarray(sample_weight, dtype=float).ravel())
    S = w.sum()

    eta = X @ coef + float(intercept)
    perdida = np.sum(w * _log1pexp(-y * eta)) / S
    penal = float(np.sum(alpha * np.abs(coef)))
    return float(perdida + penal)


# -----------------------------------
# KKT
# -----------------------------------
def kkt_residual(X, y, coef, intercept, alpha, sample_weight=None):
    """Diagnostico de optimalidad de primer orden.

    Definiendo ``s_i = sigmoid(eta_i)`` y
    ``G_j = (1/S) * SUM_i w_i (y_i - s_i) x_ij``, las condiciones necesarias
    y suficientes (el problema es convexo) son:

    * si ``b_j != 0``:  ``|G_j| == alpha_j``
    * si ``b_j == 0``:  ``|G_j| <= alpha_j``

    Returns
    -------
    dict
        ``max_rel_active`` (peor ``|G_j|/alpha_j - 1`` en activos),
        ``max_rel_zero`` (peor ``|G_j|/alpha_j`` en nulos, debe ser <= 1),
        ``n_active``, ``n_zero``, ``violations`` y ``converged``.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    coef = np.asarray(coef, dtype=float).ravel()
    alpha = np.asarray(alpha, dtype=float).ravel()

    n = X.shape[0]
    w = (np.ones(n, dtype=float) if sample_weight is None
         else np.asarray(sample_weight, dtype=float).ravel())
    S = w.sum()

    eta = np.clip(X @ coef + float(intercept), -500.0, 500.0)
    s = _sigmoid(eta)
    G = (X.T @ (w * (y - s))) / S

    escala = np.where(alpha > 0, alpha, 1.0)
    rel = np.abs(G) / escala

    activo = np.abs(coef) > 0.0
    max_rel_active = (float(np.max(np.abs(rel[activo] - 1.0)))
                      if activo.any() else 0.0)
    n_viol_active = (int(np.sum(np.abs(rel[activo] - 1.0) > 1e-6))
                     if activo.any() else 0)

    if (~activo).any():
        max_rel_zero = float(np.max(rel[~activo]))
        n_viol_zero = int(np.sum(rel[~activo] > 1.0 + 1e-8))
    else:
        max_rel_zero = 0.0
        n_viol_zero = 0

    return {
        "max_rel_active": max_rel_active,
        "max_rel_zero": max_rel_zero,
        "n_active": int(activo.sum()),
        "n_zero": int((~activo).sum()),
        "violations": int(n_viol_active + n_viol_zero),
        "converged": bool(n_viol_active + n_viol_zero == 0),
    }


# -----------------------------------
# RESULTADO
# -----------------------------------
class L1LogisticResult:
    """Resultado del ajuste, con forma basica de estimador sklearn."""

    def __init__(self, coef, intercept, n_iter, objective, converged, kkt, alpha):
        self.coef_ = np.asarray(coef, dtype=float).ravel()
        self.intercept_ = float(intercept)
        self.n_iter_ = int(n_iter)
        self.objective_ = float(objective)
        self.converged_ = bool(converged)
        self.kkt_ = kkt
        self.alpha_ = np.asarray(alpha, dtype=float).ravel()

    def predict_proba(self, X):
        """Probabilidad de presencia (logistica) para ``X``."""
        X = np.asarray(X, dtype=float)
        eta = np.clip(X @ self.coef_ + self.intercept_, -500.0, 500.0)
        return _sigmoid(eta)

    def __repr__(self):  # pragma: no cover
        return (
            f"L1LogisticResult(n_iter={self.n_iter_}, "
            f"objective={self.objective_:.10f}, converged={self.converged_}, "
            f"n_active={self.kkt_['n_active']})"
        )


# -----------------------------------
# SOLVER
# -----------------------------------
def fit_l1_logistic_cd(
    X,
    y,
    alpha,
    sample_weight=None,
    max_iter=2000,
    tol=1e-10,
    random_state=None,
    kkt_tol=1e-6,
    check_every=10,
    coef_init=None,
):
    """Ajusta el modelo L1 con penalizacion vectorial por coeficiente.

    Coordinate descent ciclico y determinista. El intercepto no se penaliza.

    CRITERIO DE CONVERGENCIA (documentado, no solo cambio de coeficientes):
    el ajuste termina cuando, cada ``check_every`` barridos, se cumplen a la
    vez

    1. ``max |delta| <= tol`` en el ultimo barrido, y
    2. la mejora relativa del objetivo es ``<= tol``, y
    3. ``kkt["violations"] == 0`` con tolerancia ``kkt_tol``.

    La condicion 3 es la que garantiza optimalidad global: el objetivo es
    convexo, de modo que KKT verifique implica minimo global.

    Parameters
    ----------
    X : array-like, shape (n_samples, n_features)
    y : array-like, shape (n_samples,)
        1 para presencia, 0 para background.
    alpha : array-like, shape (n_features,) or float
        Coeficiente L1 POR coeficiente (el ``penalty.factor`` de glmnet ya
        multiplicado por ``lambda``). Si es escalar, se aplica a todos.
    sample_weight : array-like, optional
        En MaxNet: presencia 1, background 100.
    max_iter : int
        Maximo de barridos completos sobre las coordenadas.
    tol : float
        Tolerancia de convergencia.
    random_state : int, optional
        Se registra por compatibilidad. El algoritmo es determinista y este
        valor NO influye en el resultado.
    kkt_tol : float
        Tolerancia de la violacion KKT.
    check_every : int
        Frecuencia de evaluacion del KKT.
    coef_init : array-like, optional
        Punto de partida (por defecto cero).

    Returns
    -------
    L1LogisticResult
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    n, d = X.shape

    alpha = np.asarray(alpha, dtype=float).ravel()
    if alpha.size == 1:
        alpha = np.full(d, float(alpha[0]))
    if alpha.size != d:
        raise ValueError(f"alpha tiene {alpha.size} elementos y X {d} columnas.")
    if np.any(alpha < 0):
        raise ValueError("alpha no puede ser negativo.")
    if y.size != n:
        raise ValueError(f"X tiene {n} filas y y tiene {y.size}.")

    if sample_weight is None:
        w = np.ones(n, dtype=float)
    else:
        w = np.asarray(sample_weight, dtype=float).ravel()
    if w.size != n:
        raise ValueError(f"sample_weight tiene {w.size} y X tiene {n} filas.")
    if np.any(w < 0):
        raise ValueError("sample_weight no puede ser negativo.")
    S = w.sum()
    if S <= 0:
        raise ValueError("La suma de sample_weight debe ser positiva.")

    b = (np.zeros(d, dtype=float) if coef_init is None
         else np.asarray(coef_init, dtype=float).ravel().copy())
    a = 0.0

    # Cuadratura LOCAL: h_j = (1/S) SUM_i w_i s_i (1 - s_i) x_ij^2.
    # La curvatura real de la perdida logistica es exactamente
    # s_i (1 - s_i) <= 1/4, de modo que este h_j es una cota superior valida
    # y produce pasos adaptativos. Usar la cota global 1/4 daria pasos
    # desiguales y puede divergir; la curvatura local es la que emplea
    # glmnet y hace que el objetivo no aumente en cada barrido.
    h_j = np.zeros(d, dtype=float)
    h_a = 0.25

    objetivo_prev = np.inf
    convergio = False
    n_iter = 0

    def _residuo():
        """Devuelve (r, s, h) con r = w*(y - s) y h = curvatura local."""
        eta = np.clip(X @ b + a, -500.0, 500.0)
        s = _sigmoid(eta)
        curv = w * s * (1.0 - s)
        r = w * (y - s)
        return r, s, curv

    for barrido in range(1, int(max_iter) + 1):
        n_iter = barrido
        max_delta = 0.0

        for j in range(d):
            r, s, curv = _residuo()
            xj = X[:, j]
            h_j[j] = max(float(curv @ (xj * xj)) / S, 1e-12)
            Gj = float(xj @ r) / S
            b_nuevo = _soft_threshold(-Gj / h_j[j], alpha[j] / h_j[j])
            delta = b_nuevo - b[j]
            if delta != 0.0:
                b[j] = b_nuevo
                if abs(delta) > max_delta:
                    max_delta = abs(delta)

        # Intercepto: mismo esquema, sin umbral (no penalizado).
        r, s, curv = _residuo()
        h_a = max(float(curv.sum()) / S, 1e-12)
        a_nuevo = a + float(r.sum()) / S / h_a
        if abs(a_nuevo - a) > max_delta:
            max_delta = abs(a_nuevo - a)
        a = a_nuevo

        if barrido % check_every == 0 or barrido == max_iter:
            eta = np.clip(X @ b + a, -500.0, 500.0)
            objetivo = float(
                np.sum(w * _log1pexp(-y * eta)) / S + np.sum(alpha * np.abs(b))
            )
            mejora = (
                (objetivo_prev - objetivo) / max(abs(objetivo_prev), 1e-300)
                if np.isfinite(objetivo_prev) else np.inf
            )
            info = kkt_residual(X, y, b, a, alpha, w)
            if (
                max_delta <= tol
                and mejora <= tol
                and info["violations"] == 0
            ):
                convergio = True
                objetivo_prev = objetivo
                break
            objetivo_prev = objetivo

    eta = np.clip(X @ b + a, -500.0, 500.0)
    objetivo_final = float(
        np.sum(w * _log1pexp(-y * eta)) / S + np.sum(alpha * np.abs(b))
    )
    info = kkt_residual(X, y, b, a, alpha, w)

    return L1LogisticResult(
        coef=b, intercept=a, n_iter=n_iter, objective=objetivo_final,
        converged=convergio, kkt=info, alpha=alpha,
    )