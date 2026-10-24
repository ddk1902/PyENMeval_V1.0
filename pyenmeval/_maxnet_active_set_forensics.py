"""
AUTOPSIA DEL ACTIVE SET en el lambda divergente.

ESTADO: modulo aislado de observacion. NO modifica produccion ni el solver.

QUE HACE
--------
Replica el ciclo de coordenadas de ``lognet2n`` (glmnet) con instrumentacion,
SIN cambiar ninguna regla:

* regla fuerte ``|g_k| > tlam*vp_k``
* barrido ``u = g_k + xv_k*b_k``; ``b_k = sign(u) max(|u|-al1*vp_k,0)/xv_k``
* intercepto ``b0 += sum(r)/xmz``
* salida ``dlx < shr``  (L1946 / L1980)
* reentrada sobre candidatos FUERA del activo (L2018-2029)

VALIDACION
----------
``replicar_sin_traza`` debe reproducir BIT A BIT la trayectoria del solver
real (``_glmnet_l1_cd.fit_glmnet_l1_path``). Si no coincide, la autopsia no
es creible y el modulo se detiene.

NO se modifica ``_glmnet_l1_cd.py``: aqui se reimplementa su ciclo para poder
observar el estado ANTES y DESPUES de ``dlx < shr``.
"""

import os

import numpy as np
import pandas as pd

__all__ = [
    "replicar_sin_traza", "replicar_con_traza", "cargar_caso",
    "preparar_datos", "validar_contra_solver",
]


def _sigmoide(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -500.0, 500.0)))


def preparar_datos(caso, raiz=None):
    """Carga ``mm``, ``p``, ``w``, ``reg`` y ``lambda`` de un caso."""
    raiz = raiz or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    d = os.path.join(raiz, ".audit_r", "mv46", caso)

    def L(n):
        return pd.read_csv(os.path.join(d, n)).values

    mm = L("mm.csv")
    p = L("p.csv").ravel()
    w = L("w.csv").ravel()
    reg = L("reg.csv").ravel()
    lam = L("lambda.csv").ravel()
    beta_r = np.ascontiguousarray(L("beta_path.csv").T)
    a0_r = L("a0_path.csv").ravel()
    return mm, p, w, reg, lam, beta_r, a0_r


def _normalizar(w, reg, n):
    """Mismas normalizaciones que ``preparar`` en ``_glmnet_l1_cd``."""
    sw = float(np.sum(w))
    wn = np.asarray(w, float) / sw
    vf = float(np.sum(reg))
    vp = np.asarray(reg, float) * n / vf if vf > 0 else np.ones(n)
    return wn, vp


def _dev0(X, y, w):
    q0 = min(max(float(np.sum(w * y)), 1e-12), 1.0 - 1e-12)
    b0_0 = float(np.log(q0 / (1.0 - q0)))
    # dev1 = -(bz*q0 + log(1-q0)), que equivale a -SUM w[y log q + (1-y) log(1-q)].
    # El factor es -1, NO -2: es la devianza, no el doble de la devianza.
    dev1 = -float(np.sum(w * (y * np.log(_sigmoide(np.full(X.shape[0], b0_0)))
                              + (1.0 - y) * np.log1p(
                                  -_sigmoide(np.full(X.shape[0], b0_0))))))
    d = dev1
    for i in range(X.shape[0]):
        if y[i] > 0:
            d += w[i] * y[i] * float(np.log(y[i]))
        elif y[i] < 1:
            d += w[i] * (1.0 - y[i]) * float(np.log(1.0 - y[i]))
    return float(d)


def _barrido(X, y, beta, b0, ixx, al1, al2, vp, v, xmz, xv, r, registra=None,
             al=0.0, shr=0.0, fase=""):
    """Un barrido de coordenadas. Devuelve ``(dlx, r, n_toc, b0)``.

    ``b0`` es una celda de una lista para que la actualizacion del intercepto
    persista para el llamante, igual que en el solver real.

    ``v`` es ``w * q * (1 - q)``, NO ``w``: el solver descuenta el residuo con
    ``r_local -= d * v * X[:, k]`` (newGLMnet_e.f90 L2072). Como ``q`` puede
    ser ~1e-3, ``v`` es dos o tres ordenes de magnitud menor que ``w``; usar
    ``w`` por error hace divergir el ciclo.

    ``registra`` es una lista opcional a la que se anade un registro por
    variable tocada. No altera el calculo.
    """
    if not isinstance(b0, list):
        b0 = [float(b0)]
    dlx = 0.0
    r_local = r.copy()
    n_toc = 0
    for k in np.flatnonzero(ixx):
        gk = float(X[:, k] @ r_local)
        bk = float(beta[k])
        u = gk + xv[k] * bk
        a = abs(u) - al1 * vp[k]
        nuevo = 0.0
        if a > 0.0:
            sgnu = np.sign(u) if u != 0.0 else 1.0
            nuevo = sgnu * a / (xv[k] + vp[k] * al2)
        d = nuevo - bk
        if d == 0.0:
            continue
        beta[k] = nuevo
        paso = xv[k] * d * d
        if paso > dlx:
            dlx = paso
        r_local -= d * v * X[:, k]
        n_toc += 1
        if registra is not None:
            registra.append({
                "fase": fase, "k": int(k), "beta_before": bk,
                "beta_after": float(nuevo), "delta_beta": float(d),
                "xv": float(xv[k]), "u": float(u), "au": float(a),
                "gradient": float(gk), "tlam_vp": float(al * vp[k]),
                "al1_vp": float(al1 * vp[k]), "vp": float(vp[k]),
                "dlx_parcial": float(paso), "siguiente_activo": float(nuevo) != 0.0,
            })
    if xmz > 1e-300:
        d0 = float(np.sum(r_local)) / xmz
        if d0 != 0.0:
            b0[0] = b0[0] + d0
            p0 = xmz * d0 * d0
            if p0 > dlx:
                dlx = p0
            r_local -= d0 * v
            if registra is not None:
                registra.append({
                    "fase": fase + ":intercepto", "k": -1,
                    "beta_before": np.nan, "beta_after": np.nan,
                    "delta_beta": float(d0), "xv": float(xmz), "u": np.nan,
                    "au": np.nan, "gradient": float(np.sum(r_local)),
                    "tlam_vp": np.nan, "al1_vp": np.nan, "vp": np.nan,
                    "dlx_parcial": float(p0),
                    "siguiente_activo": np.nan,
                })
    return dlx, r_local, n_toc, float(b0[0])


def replicar_sin_traza(X, y, w_raw, reg, lambdas, thresh, max_iter=100000,
                       kopt=0):
    """Replica EXACTA del ciclo de ``_glmnet_l1_cd``, sin instrumentar.

    Traduccion literal de ``fit_glmnet_l1_path``: mismas formulas, mismo
    orden, misma persistencia del intercepto y del residuo. Se usa para
    VALIDAR que la instrumentacion posterior es creible: si esta funcion no
    coincide bit a bit con el solver real, la autopsia no sirve.
    """
    w, vp = _normalizar(w_raw, reg, X.shape[1])
    shr = float(thresh) * _dev0(X, y, w)

    q0 = min(max(float(w @ y), 1e-12), 1.0 - 1e-12)
    beta = np.zeros(X.shape[1])
    b0 = float(np.log(q0 / (1.0 - q0)))
    betas, ints = [], []

    for al in lambdas:
        al = float(al)
        al1, al2, tlam = al, 0.0, (2.0 * al - al)

        # --- estado del lambda (L1990-2008) ---
        q = _sigmoide(np.clip(X @ beta + b0, -500.0, 500.0))
        v = w * q * (1.0 - q)
        r = w * (y - q)
        xmz = float(np.sum(v))
        xv = (v @ (X * X)) if kopt == 0 else 0.25 * (X * X).T @ w
        g = X.T @ r
        ixx = np.abs(g) > (tlam * vp)

        # --- ciclo de coordenadas (L1926-1946) ---
        for _ in range(int(max_iter)):
            dlx = 0.0
            r_local = r.copy()
            for k in np.flatnonzero(ixx):
                gk = float(X[:, k] @ r_local)
                bk = beta[k]
                u = gk + xv[k] * bk
                a = abs(u) - al1 * vp[k]
                nuevo = 0.0
                if a > 0.0:
                    sgnu = np.sign(u) if u != 0.0 else 1.0
                    nuevo = sgnu * a / (xv[k] + vp[k] * al2)
                d = nuevo - bk
                if d == 0.0:
                    continue
                beta[k] = nuevo
                paso = xv[k] * d * d
                if paso > dlx:
                    dlx = paso
                r_local -= d * v * X[:, k]
            if xmz > 1e-300:
                d0 = float(np.sum(r_local)) / xmz
                if d0 != 0.0:
                    b0 += d0
                    paso0 = xmz * d0 * d0
                    if paso0 > dlx:
                        dlx = paso0
                    r_local -= d0 * v
            r = r_local
            if dlx < shr:
                break

        # --- reentrada (L2018-2029) ---
        q_re = _sigmoide(np.clip(X @ beta + b0, -500.0, 500.0))
        v_re = w * q_re * (1.0 - q_re)
        r_re = w * (y - q_re)
        xmz_re = float(np.sum(v_re))
        g_re = X.T @ r_re
        revisa = np.abs(g_re) > (al1 * vp)
        if revisa.any():
            ixx = revisa
            n_extra = 0
            while n_extra < int(max_iter):
                n_extra += 1
                q_c = _sigmoide(np.clip(X @ beta + b0, -500.0, 500.0))
                v_c = w * q_c * (1.0 - q_c)
                r_c = w * (y - q_c)
                xmz_c = float(np.sum(v_c))
                xv_c = v_c @ (X * X)
                dlx, r_c, n_toc, b0f = _barrido(X, y, beta, [b0], ixx, al1,
                                                 al2, vp, v_c, xmz_c, xv_c, r_c)
                b0 = b0f
                if dlx < shr:
                    break
                g_now = X.T @ r_c
                nuevos = np.abs(g_now) > (al1 * vp)
                if not nuevos.any():
                    break
                ixx = ixx | nuevos

        betas.append(beta.copy())
        ints.append(float(b0))

    return (np.asarray(betas), np.asarray(ints))


def validar_contra_solver(caso, thresh=1e-9, raiz=None):
    """Comprueba que la replica reproduce al solver REAL, bit a bit.

    Se comparan las trayectorias COMPLETAS (200 lambdas), no un punto: si el
    ciclo reimplementado no fuera identico, la autopsia no seria creible.
    """
    from ._glmnet_l1_cd import fit_glmnet_l1_path

    mm, p, w, reg, lam, _br, _ar = cargar_caso(caso, raiz)
    b_ref, a_ref = replicar_sin_traza(mm, p, w, reg, lam, thresh)
    res = fit_glmnet_l1_path(mm, p, reg, sample_weight=w, n_lambda=len(lam),
                             lambda_max=1e4, thresh=thresh)
    b_sol = np.asarray(res.coef_path_, dtype=float)
    a_sol = np.asarray(res.intercept_path_, dtype=float)
    db = float(np.abs(b_ref - b_sol).max())
    da = float(np.abs(a_ref - a_sol).max())
    return (db == 0.0 and da == 0.0), db, da


def cargar_caso(caso, raiz=None):
    raiz = raiz or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    d = os.path.join(raiz, ".audit_r", "mv46", caso)
    dp = os.path.join(raiz, ".audit_r", "pred", caso)

    def L(dd, n):
        return pd.read_csv(os.path.join(dd, n)).values

    mm = L(d, "mm.csv"); p = L(d, "p.csv").ravel()
    w = L(d, "w.csv").ravel(); reg = L(d, "reg.csv").ravel()
    lam = L(d, "lambda.csv").ravel()
    beta_r = np.ascontiguousarray(L(d, "beta_path.csv").T)
    a0_r = L(d, "a0_path.csv").ravel()
    return mm, p, w, reg, lam, beta_r, a0_r


def replicar_con_traza(X, y, w_raw, reg, lambdas, thresh, i_objetivo,
                       max_iter=100000):
    """Replica la trayectoria y registra en detalle el lambda ``i_objetivo``.

    No cambia ninguna regla: solo observa el estado justo ANTES y DESPUES de
    ``dlx < shr``, y la reevaluacion de candidatos externos.
    """
    w, vp = _normalizar(w_raw, reg, X.shape[1])
    dev0 = _dev0(X, y, w)
    shr = float(thresh) * dev0

    q0 = min(max(float(np.sum(w * y)), 1e-12), 1.0 - 1e-12)
    beta = np.zeros(X.shape[1])
    b0 = [float(np.log(q0 / (1.0 - q0)))]
    pasos = []
    traza = []
    estados = []

    for i, al in enumerate(lambdas):
        al = float(al)
        al1, al2, tlam = al, 0.0, (2.0 * al - al)
        q = _sigmoide(np.clip(X @ beta + b0[0], -500.0, 500.0))
        v = w * q * (1.0 - q)
        r = w * (y - q)
        xmz = float(np.sum(v))
        xv = v @ (X * X)
        g = X.T @ r
        ixx = np.abs(g) > (tlam * vp)
        reg_i = (i == i_objetivo)

        n_pas = 0
        for it in range(int(max_iter)):
            n_pas += 1
            reg = [] if reg_i else None
            dlx, r, nt, b0f = _barrido(X, y, beta, b0, ixx, al1, al2, vp, v,
                                     xmz, xv, r, registra=reg, al=al,
                                     shr=shr, fase="barrido.%d" % it)
            b0[0] = b0f
            if reg_i:
                for row in reg:
                    row.update({"lambda_index": i + 1, "lambda": al,
                                "iteracion": it + 1, "shr": shr,
                                "dlx_ciclo": dlx, "dlx_sobre_shr": dlx / shr,
                                "n_activos_antes": int(np.count_nonzero(beta))})
                traza.extend(reg)
            if dlx < shr:
                if reg_i:
                    estados.append({
                        "lambda_index": i + 1, "lambda": al, "iteracion": it + 1,
                        "dlx": dlx, "shr": shr, "dlx_sobre_shr": dlx / shr,
                        "x_activo": int(np.count_nonzero(beta)),
                        "n_ixx": int(ixx.sum()),
                        "soporte": str(sorted(np.flatnonzero(beta).tolist())),
                        "ixx": str(sorted(np.flatnonzero(ixx).tolist())),
                        "beta": beta.copy(),
                    })
                break

        # --- reevaluacion de candidatos externos (L2018-2029) ---
        q_re = _sigmoide(np.clip(X @ beta + b0[0], -500.0, 500.0))
        v_re = w * q_re * (1.0 - q_re)
        r_re = w * (y - q_re)
        xmz_re = float(np.sum(v_re))
        g_re = X.T @ r_re
        umbral_re = al1 * vp
        revisa = np.abs(g_re) > umbral_re
        if reg_i:
            pendientes = np.flatnonzero(revisa & (beta == 0))
            ya_activos = np.flatnonzero(revisa & (beta != 0))
            estados[-1]["n_revisables"] = int(revisa.sum())
            estados[-1]["n_pendientes_fuera"] = int(len(pendientes))
            estados[-1]["pendientes"] = str(sorted(pendientes.tolist()))
            estados[-1]["revisables_ya_activos"] = str(sorted(ya_activos.tolist()))
            estados[-1]["g_pendientes"] = {
                int(k): float(g_re[k]) for k in pendientes}
            estados[-1]["umbral_pendientes"] = {
                int(k): float(umbral_re[k]) for k in pendientes}
        if revisa.any():
            ixx_r = revisa
            n_extra = 0
            while n_extra < int(max_iter):
                n_extra += 1
                q_c = _sigmoide(np.clip(X @ beta + b0[0], -500.0, 500.0))
                v_c = w * q_c * (1.0 - q_c)
                r_c = w * (y - q_c)
                xmz_c = float(np.sum(v_c))
                xv_c = v_c @ (X * X)
                reg2 = [] if reg_i else None
                dlx, r_c, _n, b0f = _barrido(
                    X, y, beta, b0, ixx_r, al1, al2, vp, w, xmz_c, xv_c, r_c,
                    registra=reg2, al=al, shr=shr, fase="reentrada.%d" % n_extra)
                b0[0] = b0f
                if reg_i:
                    for row in reg2:
                        row.update({"lambda_index": i + 1, "lambda": al,
                                    "iteracion_reentrada": n_extra,
                                    "shr": shr, "dlx_ciclo": dlx,
                                    "dlx_sobre_shr": dlx / shr})
                    traza.extend(reg2)
                if dlx < shr:
                    break
                g_now = X.T @ r_c
                nuevos = np.abs(g_now) > umbral_re
                if not nuevos.any():
                    break
                ixx_r = ixx_r | nuevos
            if reg_i:
                estados[-1]["n_pasadas_reentrada"] = n_extra
                estados[-1]["soporte_final"] = str(
                    sorted(np.flatnonzero(beta).tolist()))
        pasos.append(n_pas)
    return pasos, traza, estados
