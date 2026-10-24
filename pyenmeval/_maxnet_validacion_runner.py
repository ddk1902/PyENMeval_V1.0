"""
Runner de la bateria multivariante: PyENMeval vs MaxNet R v0.1.4.

SOLO MEDICION. No modifica el solver, no introduce tolerancias, no altera
criterios de convergencia. Clasifica las diferencias observadas.

Uso:
    python -m pyenmeval._maxnet_validacion_runner [directorio_de_referencias]
"""

import os
import sys

import numpy as np
import pandas as pd

from ._glmnet_l1_cd import fit_glmnet_l1_path, objective, preparar
from ._maxnet_validacion import generar_casos, resumen_casos

RAIZ_REF = os.path.join(os.environ.get("TEMP", "."), "mv46")


def _leer(d, n):
    return pd.read_csv(os.path.join(d, n)).values


def _sigmoide(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))


def objetivo_glmnet(X, y, beta, b0, lam, w, vp):
    """F(beta, b0) tal como la define glmnet (newGLMnet_e.f90).

        F = -sum_i w_i [ y_i log q_i + (1-y_i) log(1-q_i) ]
            + sum_j lambda * vp_j * |beta_j|

    Es la MISMA funcion que el objetivo interno del solver; se recalcula aqui
    de forma independiente para comparar soluciones, no para converger.
    """
    q = _sigmoide(X @ beta + b0)
    ent = np.sum(w * (y * np.log(q) + (1.0 - y) * np.log1p(-q)))
    pen = lam * float(np.sum(vp * np.abs(beta)))
    return float(ent + pen)


def evaluar_caso(d, lambda_max=1e4):
    """Compara PyENMeval contra R para un caso. Solo mide."""
    mm = _leer(d, "mm.csv")
    p = _leer(d, "p.csv").ravel()
    w = _leer(d, "w.csv").ravel()
    reg = _leer(d, "reg.csv").ravel()
    lam_r = _leer(d, "lambda.csv").ravel()
    # R guarda ``m$beta`` como (n_features x n_lambda); el solver usa
    # (n_lambda x n_features). Se transpone para comparar.
    bp_r = np.ascontiguousarray(_leer(d, "beta_path.csv").T)
    a0_r = _leer(d, "a0_path.csv").ravel()
    b200_r = _leer(d, "beta200.csv").ravel()
    sup_r = set(np.flatnonzero(b200_r != 0).tolist())

    prep = preparar(mm, w, reg)
    wn, vp = prep["w"], prep["vp"]

    res = fit_glmnet_l1_path(
        mm, p, reg, sample_weight=w, n_lambda=200, lambda_max=lambda_max,
    )
    bp_py = np.asarray(res.coef_path_, dtype=float)
    a0_py = np.asarray(res.intercept_path_, dtype=float)
    b200_py = bp_py[-1]
    sup_py = set(np.flatnonzero(b200_py != 0).tolist())

    dif = np.abs(bp_py - bp_r)
    return {
        "nombre": os.path.basename(d),
        "n_feat": mm.shape[1],
        "n_obs": mm.shape[0],
        "lam200_r": lam_r[-1],
        "lam200_py": float(np.asarray(res.lambdas_)[-1]),
        "dlam": abs(float(np.asarray(res.lambdas_)[-1]) - lam_r[-1]),
        "act_py": len(sup_py),
        "act_r": len(sup_r),
        "max_db": float(dif.max()),
        "max_db_200": float(dif[-1].max()),
        "max_da0": float(np.abs(a0_py - a0_r).max()),
        "da0_200": float(abs(a0_py[-1] - a0_r[-1])),
        "soporte_igual": sup_py == sup_r,
        "solo_py": sorted(sup_py - sup_r)[:8],
        "solo_r": sorted(sup_r - sup_py)[:8],
        "kkt_200": float(res.kkt_path_[-1]["kkt_max"]),
        "obj_py": objective(mm, p, b200_py, a0_py[-1], lam_r[-1], wn, vp),
        "obj_r": objective(mm, p, b200_r, a0_r[-1], lam_r[-1], wn, vp),
        "bp_py": bp_py, "bp_r": bp_r, "a0_py": a0_py, "a0_r": a0_r,
        "lam_r": lam_r,
    }


#: Umbrales de CLASIFICACION de la prueba de fuego. No inducen causalidad.
UMBRALES = [(1e-12, "EXACTO"), (1e-8, "NUMERICO"), (1e-5, "PEQUENO"),
            (1e-3, "SIGNIFICATIVO"), (float("inf"), "ESTRUCTURAL")]


def clasificar(d):
    """Categoria de la mayor discrepancia observada (beta o a0)."""
    for limite, nombre in UMBRALES:
        if d <= limite:
            return nombre
    return "ESTRUCTURAL"


def _resolver_carpeta(nombre, ref):
    """Localiza la carpeta de R tolerando el formato de los floats.

    La bateria declara ``regmult=1.0`` y genera el nombre ``regmult_1.0``,
    mientras el harness de R lo escribio como ``regmult_1``. No se altera la
    bateria: solo se localiza el directorio equivalente.
    """
    if os.path.isdir(os.path.join(ref, nombre)):
        return os.path.join(ref, nombre)
    alt = nombre.replace(".0", "")
    if os.path.isdir(os.path.join(ref, alt)):
        return os.path.join(ref, alt)
    alt = nombre.replace("e+0", "e")
    if os.path.isdir(os.path.join(ref, alt)):
        return os.path.join(ref, alt)
    return None


def main():
    ref = sys.argv[1] if len(sys.argv) > 1 else RAIZ_REF
    casos = generar_casos()
    filas, bloqueados, fallidos = [], [], []

    for caso in casos:
        n = caso.nombre
        carpeta = _resolver_carpeta(n, ref)
        if carpeta is None:
            bloqueados.append((n, "referencia de R ausente"))
            continue
        if getattr(caso, "lambda_max", None) is None:
            bloqueados.append((n, "lambda_max not defined"))
            continue
        try:
            # lambda_max explicito del caso: NO se recalcula.
            r = evaluar_caso(carpeta, lambda_max=float(caso.lambda_max))
            r["feature_class"] = caso.feature_class
            r["lambda_max"] = caso.lambda_max
            r["n_predictors"] = caso.n_vars + caso.colinealidad
            r["n_presencias"] = caso.npres
            r["n_background"] = caso.nbg
            r["addsamp"] = caso.addsamplestobackground
            r["clasificacion"] = clasificar(max(r["max_db"], r["max_da0"]))
            filas.append(r)
        except Exception as exc:
            fallidos.append((n, "%s: %s" % (type(exc).__name__, exc)))

    df = pd.DataFrame([{k: v for k, v in f.items()
                        if not isinstance(v, (np.ndarray, set))}
                       for f in filas])
    return filas, df, bloqueados, fallidos


if __name__ == "__main__":
    filas, df, bloq, fall = main()
    pd.set_option("display.width", 250)
    pd.set_option("display.max_columns", 50)
    print(df.to_string(index=False))
    print()
    print("casos evaluados: %d   bloqueados: %d   fallidos: %d"
          % (len(filas), len(bloq), len(fall)))
    for n, m in bloq:
        print("  BLOCKED %-18s %s" % (n, m))
    for n, m in fall:
        print("  FAILED  %-18s %s" % (n, m))
