"""
EXPERIMENTO DECISIVO -- barrido de ``thresh`` frente a MaxNet R v0.1.4.

ESTADO: modulo aislado de medicion. NO modifica produccion ni el solver.

PREGUNTA
--------
La discrepancia Py vs glmnet 4.1.10 se debe EXCLUSIVAMENTE al criterio de
parada ``shr = thresh * dev0``, o hay una discrepancia algoritmica real?

METODOLOGIA
-----------
Para cada caso y cada ``thresh`` se registra, SIN tocar el solver:

* ``beta``, ``a0``, ``alpha``, ``entropy``
* objetivo ``F`` (definicion de glmnet, calculada aqui de forma independiente)
* KKT residual calculado INDEPENDIENTEMENTE del criterio de parada
* soporte y numero de activos
* ``nlp`` (iteraciones), tiempo, y ``shr`` efectivo
* predicciones ``link/exponential/cloglog/logistic`` sobre los MISMOS puntos
  que R (``mmgrid.csv`` en ``.audit_r/pred/``)

ESCENARIOS QUE EL EXPERIMENTO DEBE SEPARAR
-------------------------------------------
A. ``F``, ``beta`` y ``pred`` convergen a R      -> la tolerancia explica
B. ``F`` converge, ``beta`` no, pero ``pred`` si   -> soluciones equivalentes
C. ``F`` converge, ``beta``/``pred`` no           -> la tolerancia NO basta
D. ``thresh`` deja de cambiar el resultado         -> discrepancia algoritmica

KKT
---
El KKT se calcula aqui desde cero, con la definicion de optimizacion:

    g_k  = X_k' w (y - q),        q = sigmoid(X beta + b0)
    activo:   |g_k| - lambda*vp_k
    inactivo: max(|g_k| - lambda*vp_k, 0)

NO se usa ``dlx < shr`` como sustituto de KKT.
"""

import os
import time

import numpy as np
import pandas as pd

from ._glmnet_l1_cd import fit_glmnet_l1_path, preparar
from ._maxnet_predict import calcular_alpha_entropy, indices_activos
from ._maxnet_prediction_validation import maxnet_salidas

__all__ = [
    "THRESH_GRID", "CASOS_MINIMOS", "objetivo_f", "kkt_independiente",
    "evaluar_thresh",
]

#: Barrido solicitado.
THRESH_GRID = [1e-5, 1e-6, 1e-7, 1e-8, 1e-9, 1e-10, 1e-11, 1e-12, 1e-13]

#: Casos minimos de la Fase 1.
CASOS_MINIMOS = ["clase_LQH", "semilla_1", "bg_false_small", "clase_LQT",
                 "clase_LQHPT"]


def _raiz(nombre=None):
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _leer(d, n):
    return pd.read_csv(os.path.join(d, n)).values


def _sigmoide(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))


def objetivo_f(X, y, beta, b0, lam, w, vp):
    """F(beta, b0) tal como la define glmnet, con ``w`` ya normalizado.

        F = -sum_i w_i [ y_i log q_i + (1-y_i) log(1-q_i) ]
            + sum_j lambda * vp_j * |beta_j|
    """
    q = _sigmoide(X @ beta + b0)
    ent = float(np.sum(w * (y * np.log(q) + (1.0 - y) * np.log1p(-q))))
    return ent + lam * float(np.sum(vp * np.abs(beta)))


def dev0_de(X, y, w):
    """Devianza nula, la MISMA que usa el solver (``lognet2n`` L2041-2045).

    ``dev0`` depende solo del intercepto: se evalua sobre un vector de ceros
    con la misma forma de filas que ``X`` (no una matriz de ceros, que
    produciria un resultado por columna).
    """
    q0 = min(max(float(np.sum(w * y)), 1e-12), 1.0 - 1e-12)
    b0_0 = float(np.log(q0 / (1.0 - q0)))
    q = _sigmoide(np.full(X.shape[0], b0_0))
    dev1 = -2.0 * float(np.sum(w * (y * np.log(q) + (1.0 - y) * np.log1p(-q))))
    d = dev1
    for i in range(X.shape[0]):
        if y[i] > 0:
            d += w[i] * y[i] * float(np.log(y[i]))
        elif y[i] < 1:
            d += w[i] * (1.0 - y[i]) * float(np.log(1.0 - y[i]))
    return float(d)


def kkt_independiente(X, y, beta, b0, lam, w, vp):
    """KKT residual desde la definicion, NO desde ``dlx``.

    Returns
    -------
    (max_activa, max_inactiva)
    """
    q = _sigmoide(X @ beta + b0)
    r = w * (y - q)
    g = X.T @ r
    viol = np.abs(g) - lam * vp
    act = np.abs(beta) > 0
    v_act = float(np.max(viol[act])) if act.any() else 0.0
    v_in = float(np.max(np.maximum(viol[~act], 0.0))) if (~act).any() else 0.0
    return v_act, v_in


def evaluar_thresh(caso, thresh, raiz=None, lambda_max=1e4):
    """Ejecuta el solver con un ``thresh`` y compara con R. Solo mide."""
    raiz = raiz or _raiz()
    dm = os.path.join(raiz, ".audit_r", "mv46", caso)
    dp = os.path.join(raiz, ".audit_r", "pred", caso)

    mm = _leer(dm, "mm.csv")
    p = _leer(dm, "p.csv").ravel()
    w = _leer(dm, "w.csv").ravel()
    reg = _leer(dm, "reg.csv").ravel()
    lam = float(_leer(dm, "lambda.csv").ravel()[-1])

    prep = preparar(mm, w, reg)
    wn, vp = prep["w"], prep["vp"]
    dev0 = dev0_de(mm, p, wn)
    shr = float(thresh) * dev0

    t0 = time.perf_counter()
    res = fit_glmnet_l1_path(mm, p, reg, sample_weight=w, n_lambda=200,
                             lambda_max=lambda_max, thresh=thresh)
    dt = time.perf_counter() - t0

    beta = np.asarray(res.coef_path_[-1], dtype=float)
    a0 = float(res.intercept_path_[-1])
    activo = indices_activos(beta)
    betas = beta[activo]
    alpha, entropy = calcular_alpha_entropy(mm[p == 0], betas, clamp=False,
                                            indices=activo)

    beta_r = _leer(dp, "beta200_R.csv").ravel()
    a0_r = float(_leer(dp, "a0_R.csv").ravel()[0])
    alpha_r = float(_leer(dp, "alpha_R.csv").ravel()[0])
    ent_r = float(_leer(dp, "entropy_R.csv").ravel()[0])
    sup_r = set(np.flatnonzero(beta_r != 0).tolist())
    act_r = np.flatnonzero(beta_r != 0)
    betas_r = beta_r[act_r]

    f_py = objetivo_f(mm, p, beta, a0, lam, wn, vp)
    f_r = objetivo_f(mm, p, beta_r, a0_r, lam, wn, vp)
    kkt_a, kkt_i = kkt_independiente(mm, p, beta, a0, lam, wn, vp)
    kkt_a_r, kkt_i_r = kkt_independiente(mm, p, beta_r, a0_r, lam, wn, vp)

    mmg = _leer(dp, "mmgrid.csv")
    sp = maxnet_salidas(mmg[:, activo], betas, alpha, entropy)
    sr = maxnet_salidas(mmg[:, act_r], betas_r, alpha_r, ent_r)
    difs = {k: float(np.abs(sp[k] - sr[k]).max())
            for k in ("link", "exponential", "cloglog", "logistic")}

    return {
        "case": caso, "thresh": float(thresh), "shr": shr, "dev0": dev0,
        "n_features": int(mm.shape[1]),
        "max_db": float(np.abs(beta - beta_r).max()),
        "abs_da0": abs(a0 - a0_r),
        "abs_dalpha": abs(alpha - alpha_r),
        "abs_dentropy": abs(entropy - ent_r),
        "f_py": f_py, "f_r": f_r, "df": f_py - f_r,
        "kkt_act_py": kkt_a, "kkt_inact_py": kkt_i,
        "kkt_act_r": kkt_a_r, "kkt_inact_r": kkt_i_r,
        "soporte_py": sorted(activo.tolist()),
        "soporte_r": sorted(sup_r),
        "soporte_igual": set(activo.tolist()) == sup_r,
        "n_act_py": int(activo.size), "n_act_r": int(act_r.size),
        "nlp": int(np.asarray(res.n_iter_path_).sum()), "tiempo_s": dt,
        "max_dpred": max(difs.values()),
        "rmse_logistic": float(np.sqrt(np.mean(
            (sp["logistic"] - sr["logistic"]) ** 2))),
        **{"max_d_" + k: v for k, v in difs.items()},
    }


def trayectoria(caso, thresh, raiz=None, lambda_max=1e4):
    """Trayectoria completa (beta, a0) de Py para un thresh dado."""
    raiz = raiz or _raiz()
    dm = os.path.join(raiz, ".audit_r", "mv46", caso)
    mm = _leer(dm, "mm.csv")
    p = _leer(dm, "p.csv").ravel()
    w = _leer(dm, "w.csv").ravel()
    reg = _leer(dm, "reg.csv").ravel()
    res = fit_glmnet_l1_path(mm, p, reg, sample_weight=w, n_lambda=200,
                             lambda_max=lambda_max, thresh=thresh)
    return (np.asarray(res.coef_path_, dtype=float),
            np.asarray(res.intercept_path_, dtype=float),
            np.asarray(res.lambdas_, dtype=float))
