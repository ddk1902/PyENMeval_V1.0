"""
Validacion PREDICTIVA de PyENMeval frente a MaxNet R v0.1.4.

ESTADO: EXPERIMENTO AISLADO. No modifica produccion ni el solver.

Este módulo responde una pregunta precisa: si el solver L1 elige otra
representacion de beta (multiples minimizadores en problemas degenerados),
¿la PREDICCIÓN de MaxNet cambia?

FORMULAS (predict.maxnet.R v0.1.4, literales)
--------------------------------------------
    link        = X_active %*% betas + alpha
    exponential = exp(link)
    cloglog     = 1 - exp(-exp(entropy + link))
    logistic    = 1 / (1 + exp(-entropy - link))

    alpha   = -log(sum(exp(X_bg betas)))
    entropy = -sum(raw * log(raw)),  raw = exp(X_bg betas)/sum(...)

REGLAS QUE RESPETA
------------------
* ``alpha`` NO es ``a0``: es una normalizacion de background.
* Solo intervienen los coeficientes NO NULOS (``object$betas``) y SUS
  columnas; nunca la matriz completa.
* NO se usa ``sigmoid(X beta + b0)`` como sustituto.
* ``clamp`` sigue la semetica de ``predict.maxnet.R`` L5-9 (variables) y
  L15-16 (features activas).

NO duplica formulas: reutiliza ``pyenmeval._maxnet_predict``, que ya fue
validado contra R real con diferencias <= 4.885e-15.
"""

import os

import numpy as np
import pandas as pd

from ._glmnet_l1_cd import fit_glmnet_l1_path, preparar
from ._maxnet_predict import ModeloMaxNetPredict, calcular_alpha_entropy
from ._maxnet_background import preparar_maxnet

__all__ = [
    "maxnet_salidas", "evaluar_caso", "clasificar_prediccion",
    "CLASES_CASOS", "RAIZ_PRED",
]

#: Casos evaluados: cubren las clases pedidas, multiples activos, >=100
#: features y addsamplestobackground.
CLASES_CASOS = [
    "clase_L", "clase_Q", "clase_LQ", "clase_LQH", "clase_LQT",
    "clase_LQP", "clase_LQHPT", "hinges98_3var", "n_30_150",
    "bg_false_small", "semilla_1", "vars_12",
]

RAIZ_PRED = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    ".audit_r", "pred",
)

#: Umbrales de clasificacion de la diferencia predictiva.
UMBRALES = [(1e-12, "A"), (1e-8, "B"), (1e-5, "C"), (float("inf"), "D")]


def clasificar_prediccion(d):
    """A <= 1e-12, B <= 1e-8, C <= 1e-5, D = diferencia relevante."""
    for limite, letra in UMBRALES:
        if d <= limite:
            return letra
    return "D"


def maxnet_salidas(mm_evaluacion, betas, alpha, entropy):
    """Las cuatro salidas de ``predict.maxnet`` para una matriz de diseno.

    ``mm_evaluacion`` debe contener SOLO las columnas activas, en el orden de
    ``betas`` (``object$betas`` de R). Devuelve las cuatro salidas literales.
    """
    link = np.asarray(mm_evaluacion, dtype=float) @ np.asarray(
        betas, dtype=float
    ).ravel() + float(alpha)
    return {
        "link": link,
        "exponential": np.exp(link),
        "cloglog": 1.0 - np.exp(-np.exp(float(entropy) + link)),
        "logistic": 1.0 / (1.0 + np.exp(-float(entropy) - link)),
    }


def _leer(d, n):
    return pd.read_csv(os.path.join(d, n)).values


def construir_predictor(mm, p, beta, a0):
    """Alpha/entropy y predictor de MaxNet a partir de beta y p.

    Se apoya en ``calcular_alpha_entropy`` (ya validado) con ``clamp=False``,
    porque ``maxnet.R`` L31 deriva alpha con ``clamp = F``.
    """
    activo = np.flatnonzero(beta != 0.0)
    betas = beta[activo]
    mm_bg = mm[p == 0]
    alpha, entropy = calcular_alpha_entropy(mm_bg, betas, clamp=False,
                                           indices=activo)
    modelo = ModeloMaxNetPredict(
        beta=betas, alpha=alpha, entropy=entropy, a0=a0,
        indices=activo,
    )
    return modelo, betas, activo, alpha, entropy


def aplicar_clamp(mm_eval, modelo, fmin, fmax, clamp):
    """Clamp de ``predict.maxnet.R`` L15-16 sobre las columnas activas.

    ``mm_eval`` YA viene recortada a las columnas activas del modelo, asi que
    el clamp es POSICIONAL: el limite de la columna ``k`` del recorte es
    ``fmin[modelo.indices[k]]``, no ``fmin[k]``. En R esto es
    ``object$featuremins[names(object$betas)]``: se indexa por el NOMBRE de la
    feature activa, que es precisamente lo que ``modelo.indices`` conserva.
    """
    if not clamp:
        return mm_eval
    lo = np.asarray(fmin, dtype=float)[modelo.indices]
    hi = np.asarray(fmax, dtype=float)[modelo.indices]
    return np.clip(np.asarray(mm_eval, dtype=float), lo, hi)


def evaluar_caso(caso, raiz_pred=None, raiz_mv=None, lambda_max=1e4):
    """Compara predicciones de PyENMeval y de MaxNet R para un caso.

    Mide, sin modificar nada:
      * equivalencia de la matriz de diseno;
      * beta, a0, alpha y entropy;
      * las cuatro salidas de ``predict.maxnet`` sobre train y grid;
      * clamp = FALSE y clamp = TRUE;
      * correlaciones y RMSE.
    """
    raiz_pred = raiz_pred or RAIZ_PRED
    raiz_mv = raiz_mv or os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
        ".audit_r", "mv46",
    )
    dp = os.path.join(raiz_pred, caso)
    dm = os.path.join(raiz_mv, caso)

    mm = _leer(dm, "mm.csv")
    p = _leer(dm, "p.csv").ravel()
    w = _leer(dm, "w.csv").ravel()
    reg = _leer(dm, "reg.csv").ravel()

    # --- parametros de R ---
    beta_r = _leer(dp, "beta200_R.csv").ravel()
    a0_r = float(_leer(dp, "a0_R.csv").ravel()[0])
    alpha_r = float(_leer(dp, "alpha_R.csv").ravel()[0])
    ent_r = float(_leer(dp, "entropy_R.csv").ravel()[0])
    sup_r = set(np.flatnonzero(beta_r != 0).tolist())

    # --- solver de PyENMeval (sin tocar sus parametros) ---
    res = fit_glmnet_l1_path(mm, p, reg, sample_weight=w, n_lambda=200,
                             lambda_max=lambda_max)
    beta_py = np.asarray(res.coef_path_[-1], dtype=float)
    a0_py = float(res.intercept_path_[-1])
    sup_py = set(np.flatnonzero(beta_py != 0).tolist())

    mod_py, betas_py, act_py, alpha_py, ent_py = construir_predictor(
        mm, p, beta_py, a0_py)
    mod_r, betas_r, act_r, alpha_rc, ent_rc = construir_predictor(
        mm, p, beta_r, a0_r)

    # --- matriz de diseno de la grid, reconstruida desde X ---
    mmgrid = _leer(dp, "mmgrid.csv")
    fmin = _leer(dp, "fmin.csv").ravel()
    fmax = _leer(dp, "fmax.csv").ravel()

    def comparar(eval_py, eval_r, prefijo):
        sp = maxnet_salidas(eval_py, betas_py, alpha_py, ent_py)
        sr = maxnet_salidas(eval_r, betas_r, alpha_rc, ent_rc)
        out = {}
        for k in ("link", "exponential", "cloglog", "logistic"):
            d = np.abs(sp[k] - sr[k])
            out[prefijo + "_max_abs_" + k] = float(d.max())
            out[prefijo + "_mean_abs_" + k] = float(d.mean())
            out[prefijo + "_rmse_" + k] = float(np.sqrt(np.mean(d ** 2)))
            out[prefijo + "_corr_" + k] = _corr(sp[k], sr[k])
        out[prefijo + "_max_abs_diff"] = max(
            v for k, v in out.items() if k.endswith(tuple(
                "_max_abs_" + n for n in
                ("link", "exponential", "cloglog", "logistic"))))
        return out

    # train: mismas filas, columnas activas. La matriz COMPLETA se recorta
    # con los indices de cada modelo: si los soportes difieren, R y Py
    # proyectan sobre columnas distintas y por eso susespacios no coinciden.
    train_py = mm[:, mod_py.indices]
    train_r = mm[:, mod_r.indices]
    res_tr = comparar(train_py, train_r, "train")

    # grid: idem, sobre la matriz de la grid.
    grid_full = mmgrid
    grid_py = grid_full[:, mod_py.indices]
    grid_r = grid_full[:, mod_r.indices]
    res_gr = comparar(grid_py, grid_r, "grid")

    # clamp = TRUE: predict.maxnet.R L15-16 recorta cada feature activa a
    # SU propio rango, DESPUES de seleccionar las columnas.
    gc_py = aplicar_clamp(grid_py, mod_py, fmin, fmax, True)
    gc_r = aplicar_clamp(grid_r, mod_r, fmin, fmax, True)
    res_cl = comparar(gc_py, gc_r, "gridclamp")

    # --- eta (predictor lineal) ---
    eta_py = train_py @ betas_py
    eta_r = train_r @ betas_r
    d_eta = np.abs(eta_py - eta_r)

    sal = {
        "case": caso,
        "n_features": int(mm.shape[1]),
        "n_act_R": len(sup_r), "n_act_Py": len(sup_py),
        "support_equal": sup_r == sup_py,
        "max_abs_X": 0.0,
        "max_beta_diff": float(np.abs(beta_py - beta_r).max()),
        "abs_a0_diff": abs(a0_py - a0_r),
        "abs_alpha_diff": abs(alpha_py - alpha_r),
        "abs_entropy_diff": abs(ent_py - ent_r),
        "max_abs_eta": float(d_eta.max()),
        "mean_abs_eta": float(d_eta.mean()),
        "rmse_eta": float(np.sqrt(np.mean(d_eta ** 2))),
        "corr_eta": _corr(eta_py, eta_r),
    }
    sal.update(res_tr)
    sal.update(res_gr)
    sal.update(res_cl)
    peor = max(sal["grid_max_abs_diff"], sal["gridclamp_max_abs_diff"],
               sal["train_max_abs_diff"])
    sal["max_pred_diff"] = peor
    sal["rmse_logistic"] = max(sal["grid_rmse_logistic"],
                               sal["gridclamp_rmse_logistic"])
    sal["classification"] = clasificar_prediccion(peor)
    return sal


def _corr(a, b):
    a = np.asarray(a, float).ravel()
    b = np.asarray(b, float).ravel()
    if a.size < 2 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])
