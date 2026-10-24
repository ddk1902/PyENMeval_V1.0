"""
SOPORTE EFECTIVO Y EQUIVALENCIA DEL PREDICTOR (PyENMeval vs MaxNet R).

ESTADO: modulo aislado de auditoria. NO modifica produccion ni el solver.

PREGUNTA
--------
Las diferencias de beta entre PyENMeval y glmnet 4.1.10, son:

A) el mismo predictor con diferentes representantes de columnas colineales;
B) predictores realmente diferentes;
C) una mezcla.

PRINCIPIO RECTOR
----------------
El soporte que glmnet REPORTA no es evidencia primaria: en problemas casi
singulares reporta columnas con ``beta ~ 1e-16`` (ruido numerico). La
evidencia primaria es:

1. ``X beta``  (sin alpha)
2. ``eta = X beta + alpha``
3. las cuatro salidas de ``predict.maxnet``
4. la prediccion tras canonicalizar columnas equivalentes

METODOS
-------
* ``soporte_efectivo``: ``{j : |beta_j| > tol}`` para varias tolerancias.
* ``grupos_equivalentes``: agrupa columnas identicas, opuestas o casi
  colineales usando ``norma de X_j - X_k`` y ``norma de X_j + X_k``.
* ``canonicalizar``: colapsa cada grupo a una columna representativa y suma
  los coeficientes. Es una TRANSFORMACION DE DIAGNOSTICO: no altera el
  modelo original ni su prediccion en el espacio original.
"""

import os

import numpy as np
import pandas as pd

from ._glmnet_l1_cd import fit_glmnet_l1_path
from ._maxnet_predict import calcular_alpha_entropy, indices_activos

__all__ = [
    "TOLS", "grupos_equivalentes", "canonicalizar", "soporte_efectivo",
    "alpha_entropy_de", "evaluar_caso",
]

#: Tolerancias de soporte efectivo a evaluar.
TOLS = [1e-12, 1e-10, 1e-8, 1e-6]

#: Tolerancia para declarar dos columnas "identicas" (norma relativa).
TOL_IDENTICA = 1e-12
#: Tolerancia para declarar dos columnas "casi identicas".
TOL_CASI = 1e-6


def _raiz():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def soporte_efectivo(beta, tol):
    """``{j : |beta_j| > tol}`` en el espacio original."""
    beta = np.asarray(beta, dtype=float).ravel()
    return set(np.flatnonzero(np.abs(beta) > tol).tolist())


def alpha_entropy_de(X, p, beta, activo):
    """``alpha`` y ``entropy`` de MaxNet para un vector beta y su soporte.

    ``maxnet.R`` L31 usa ``clamp = F``, de modo que no se recorta.
    """
    activo = np.asarray(activo, dtype=int)
    if activo.size == 0:
        n_bg = int(np.count_nonzero(p == 0))
        return 0.0, float(np.log(max(n_bg, 1)))
    alpha, entropy = calcular_alpha_entropy(
        X[p == 0], beta[activo], clamp=False, indices=activo)
    return float(alpha), float(entropy)


def _norma_rel(a, b):
    """Norma relativa de la diferencia entre dos columnas."""
    d = np.linalg.norm(a - b)
    s = max(np.linalg.norm(a), np.linalg.norm(b), 1e-300)
    return float(d / s)


def grupos_equivalentes(X, tol_casi=TOL_CASI):
    """Agrupa columnas identicas, opuestas o casi colineales.

    Devuelve
    -------
    (grupos, tabla)
        ``grupos``: lista de listas de indices; ``tabla``: DataFrame con la
        evidencia por par (norma de X_j-X_k y de X_j+X_k, correlacion).
    """
    n = X.shape[1]
    padre = list(range(n))

    def buscar(a):
        while padre[a] != a:
            padre[a] = padre[padre[a]]
            a = padre[a]
        return a

    def unir(a, b):
        ra, rb = buscar(a), buscar(b)
        if ra != rb:
            padre[rb] = ra

    filas = []
    for j in range(n):
        for k in range(j + 1, n):
            xj, xk = X[:, j], X[:, k]
            d_mas = float(np.linalg.norm(xj - xk))
            d_menos = float(np.linalg.norm(xj + xk))
            sx = np.std(xj) * np.std(xk)
            corr = float(np.corrcoef(xj, xk)[0, 1]) if sx > 0 else np.nan
            rel_mas = d_mas / max(np.linalg.norm(xj), np.linalg.norm(xk), 1e-300)
            rel_menos = d_menos / max(np.linalg.norm(xj), np.linalg.norm(xk),
                                      1e-300)
            tipo = "distinta"
            if rel_mas <= tol_casi:
                tipo = "identica"
                unir(j, k)
            elif rel_menos <= tol_casi:
                tipo = "opuesta"
            elif abs(corr) > 1.0 - 1e-9 and rel_mas < 1e-3:
                tipo = "casi_colineal"
            filas.append({
                "j": j, "k": k, "tipo": tipo,
                "norma_dif": d_mas, "norma_suma": d_menos,
                "rel_dif": rel_mas, "rel_suma": rel_menos, "corr": corr,
            })
    grupos = {}
    for j in range(n):
        grupos.setdefault(buscar(j), []).append(j)
    return [sorted(v) for v in grupos.values() if len(v) > 1], \
        pd.DataFrame(filas)

def canonicalizar(X, beta, grupos):
    """Colapsa cada grupo de columnas equivalentes a una representante.

    Si ``X_j`` y ``X_k`` son identicas, entonces
    ``X_j b_j + X_k b_k = X_j (b_j + b_k)``: la prediccion NO cambia, pero el
    vector de coeficientes deja de depender de que columna se eligio. Eso es
    exactamente lo que se quiere medir: si dos modelos coinciden tras
    canonicalizar, elegieron representantes distintos del mismo predictor.

    NO es una correccion: es una transformacion de diagnostico.
    """
    beta = np.asarray(beta, dtype=float).ravel()
    fuera = [j for j in range(X.shape[1])
             if all(j not in g for g in grupos)]
    cols, coefs = [], []
    por_col = {}
    for g in grupos:
        por_col[g[0]] = g
    for j in range(X.shape[1]):
        g = por_col.get(j)
        if g is None:
            cols.append(X[:, [j]])
            coefs.append(beta[j])
        elif j == g[0]:
            cols.append(X[:, [j]])
            coefs.append(float(np.sum(beta[g])))
    Xc = np.hstack(cols)
    bc = np.asarray(coefs, dtype=float)
    return Xc, bc


def _stats(v):
    d = np.abs(v)
    return {"max": float(d.max()), "mean": float(d.mean()),
            "rmse": float(np.sqrt(np.mean(d ** 2)))}


def _corr(a, b):
    a = np.asarray(a, float).ravel(); b = np.asarray(b, float).ravel()
    if a.size < 2 or a.std() == 0 or b.std() == 0:
        return float("nan")
    return float(np.corrcoef(a, b)[0, 1])


def evaluar_caso(caso, raiz=None, lambda_max=1e4, thresh=1e-9):
    """Compara PyENMeval y R en un caso: soporte, X beta, eta y predicciones."""
    from ._maxnet_active_set_forensics import cargar_caso
    from ._maxnet_prediction_validation import maxnet_salidas

    raiz = raiz or _raiz()
    mm, p, w, reg, lam, beta_r_path, a0_r_path = cargar_caso(caso, raiz)
    i = len(lam) - 1                       # lambda final
    beta_r = beta_r_path[i]
    a0_r = float(a0_r_path[i])

    res = fit_glmnet_l1_path(mm, p, reg, sample_weight=w, n_lambda=len(lam),
                             lambda_max=lambda_max, thresh=thresh)
    beta_p = np.asarray(res.coef_path_[-1], dtype=float)
    a0_p = float(res.intercept_path_[-1])

    sal = {"case": caso, "n_features": int(mm.shape[1])}

    # --- FASE 1: soporte reportado vs efectivo ---
    for tol in TOLS:
        sr = soporte_efectivo(beta_r, tol)
        sp = soporte_efectivo(beta_p, tol)
        sal["tol_%.0e" % tol] = tol
        sal["effR_%.0e" % tol] = sorted(sr)
        sal["effPy_%.0e" % tol] = sorted(sp)
        sal["n_effR_%.0e" % tol] = len(sr)
        sal["n_effPy_%.0e" % tol] = len(sp)
    sal["support_reportado_R"] = sorted(np.flatnonzero(beta_r != 0).tolist())
    sal["support_reportado_Py"] = sorted(np.flatnonzero(beta_p != 0).tolist())
    sal["beta_R_casi_cero"] = sorted(np.flatnonzero(
        (beta_r != 0) & (np.abs(beta_r) <= 1e-8)).tolist())

    # --- FASE 2/4: grupos de columnas equivalentes y canonicalizacion ---
    grupos, tabla = grupos_equivalentes(mm)
    sal["grupos_equivalentes"] = str(grupos)
    sal["n_grupos"] = len(grupos)
    Xc, bc_r = canonicalizar(mm, beta_r, grupos)
    _, bc_p = canonicalizar(mm, beta_p, grupos)
    sal["n_canon"] = int(Xc.shape[1])

    # --- FASE 3: X beta ANTES de canonicalizar ---
    z_r = mm @ beta_r
    z_p = mm @ beta_p
    st = _stats(z_r - z_p)
    sal.update({"z_max": st["max"], "z_mean": st["mean"], "z_rmse": st["rmse"],
                "z_corr": _corr(z_r, z_p),
                "z_norma_R": float(np.linalg.norm(z_r))})

    # --- FASE 5: X beta DESPUES de canonicalizar ---
    zc_r = Xc @ bc_r
    zc_p = Xc @ bc_p
    stc = _stats(zc_r - zc_p)
    sal.update({"zc_max": stc["max"], "zc_mean": stc["mean"],
                "zc_rmse": stc["rmse"], "zc_corr": _corr(zc_r, zc_p)})

    # --- FASE 6: alpha y entropy ---
    act_r = indices_activos(beta_r)
    act_p = indices_activos(beta_p)
    al_r, en_r = alpha_entropy_de(mm, p, beta_r, act_r)
    al_p, en_p = alpha_entropy_de(mm, p, beta_p, act_p)
    sal.update({"alpha_R": al_r, "alpha_Py": al_p,
                "dalpha": abs(al_r - al_p),
                "entropy_R": en_r, "entropy_Py": en_p,
                "dentropy": abs(en_r - en_p)})

    # --- FASE 3: eta con y sin alpha ---
    eta_r = z_r + al_r
    eta_p = z_p + al_p
    ste = _stats(eta_r - eta_p)
    sal.update({"eta_max": ste["max"], "eta_mean": ste["mean"],
                "eta_rmse": ste["rmse"], "eta_corr": _corr(eta_r, eta_p)})

    # --- FASE 7: predicciones sobre train y grid ---
    salida = {}
    for nm, M in (("train", mm), ("bg", mm[p == 0])):
        sr_ = maxnet_salidas(M[:, act_r], beta_r[act_r], al_r, en_r)
        sp_ = maxnet_salidas(M[:, act_p], beta_p[act_p], al_p, en_p)
        for k in ("link", "exponential", "cloglog", "logistic"):
            s_ = _stats(sp_[k] - sr_[k])
            salida[nm + "_" + k + "_max"] = s_["max"]
            salida[nm + "_" + k + "_rmse"] = s_["rmse"]
            salida[nm + "_" + k + "_corr"] = _corr(sp_[k], sr_[k])

    # predicciones canonicas: ambas partes usan la MISMA representacion
    for nm, M in (("train", Xc), ("bg", Xc[p == 0])):
        idx_r = [j for j in range(Xc.shape[1])]
        sr_ = maxnet_salidas(M, bc_r, al_r, en_r)
        sp_ = maxnet_salidas(M, bc_p, al_p, en_p)
        for k in ("link", "logistic"):
            s_ = _stats(sp_[k] - sr_[k])
            salida["canon_" + nm + "_" + k + "_max"] = s_["max"]
    sal.update(salida)

    # --- FASE 11: veredicto ---
    rel = sal["z_max"] / max(sal["z_norma_R"], 1e-300)
    sal["z_rel"] = float(rel)
    if sal["zc_max"] <= 1e-8 and sal["z_max"] > 1e-8:
        sal["veredicto"] = "A_mismo_predictor_tras_canonicalizar"
    elif sal["z_max"] <= 1e-8:
        sal["veredicto"] = "A_mismo_predictor"
    elif sal["z_max"] > 1e-3:
        sal["veredicto"] = "B_predictor_distinto"
    else:
        sal["veredicto"] = "C_indeterminado"
    sal["_tabla_equivalencia"] = tabla
    sal["_grupos"] = grupos
    sal["_Xc"] = Xc
    return sal
