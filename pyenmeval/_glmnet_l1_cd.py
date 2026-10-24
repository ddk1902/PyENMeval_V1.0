"""
Solver L1 que reproduce el algoritmo de coordinate descent de ``glmnet``.

Módulo AISLADO y EXPERIMENTAL: todavía NO está conectado a
``MaxNetModel``. Su única función es demostrar que el objetivo de MaxNet se
resuelve con fidelidad, antes de considerar cualquier integración.

REFERENCIA
----------
Implementado siguiendo el código fuente real de ``glmnet 1.7``
(``src/newGLMnet_e.f90``), que es la generación usada por ``maxnet``
v0.1.4. Las equivalencias se indican junto a cada fórmula.

OBJETIVO
--------
.. math::

    F(b, b_0) = \\sum_i w_i \\log\\!\\left(1 + e^{-y_i (x_i^\\top b + b_0)}\\right)
                 + \\lambda \\sum_j vp_j |b_j|

con ``w`` y ``vp`` YA NORMALIZADOS (ver :func:`preparar`).

DIFERENCIAS RESPECTO AL FORTRAN
-------------------------------
* glmnet recorre una trayectoria completa de ``lambda`` con warm start.
  Aquí se resuelve un ``lambda`` concreto; el warm start queda como
  parámetro opcional (:func:`fit_glmnet_l1_path`).
* La inicialización de ``b0`` y del residual en el driver Fortran
  (``glmnet.f``, no distribuido en el tarball de CRAN) es
  ``NO DETERMINADA``. Aquí se usa ``b0 = 0``, ``q = 0.5``,
  ``r = w * (y - 0.5)``, que es el punto de partida exacto cuando
  ``eta = 0``.

Este módulo no depende de Java ni de ``maxent_wrapper``.
"""

import numpy as np

__all__ = [
    "L1Resultado",
    "preparar",
    "objective",
    "kkt_diagnostico",
    "fit_glmnet_l1",
    "fit_glmnet_l1_path",
]


# -----------------------------------
# FUNCIONES ESTABLES
# -----------------------------------
def _log1pexp(x):
    """``log(1 + exp(x))`` sin overflow (envuelve ``np.logaddexp``)."""
    return np.logaddexp(0.0, x)


def _sigmoid(x):
    """Sigmoide estable para ``|x|`` grande."""
    out = np.empty_like(np.asarray(x, dtype=float))
    pos = x >= 0
    out[pos] = 1.0 / (1.0 + np.exp(-x[pos]))
    ex = np.exp(x[~pos])
    out[~pos] = ex / (1.0 + ex)
    return out


# -----------------------------------
# NORMALIZACION (equivalente a elnet)
# -----------------------------------
def preparar(X, sample_weight=None, penalty_factor=None):
    """Normaliza pesos y ``penalty.factor`` exactamente como hace glmnet.

    Traduce literalmente dos lineas del Fortran:

    * ``w = w / sum(w)``                     (newGLMnet_e.f90 L594/843/1152)
    * ``vq = vq * ni / sum(vq)``             (newGLMnet_e.f90 L531/1091/1718)

    La segunda es decisiva: el ``penalty.factor`` de glmnet **se reescala
    para que sume ``ni``**. Por tanto la magnitud absoluta de ``reg`` es
    irrelevante y solo importa la proporción entre features.

    Parameters
    ----------
    X : array-like, shape (n_samples, n_features)
    sample_weight : array-like, optional
        Por defecto, pesos uniformes.
    penalty_factor : array-like, optional
        Por defecto, vector de unos.

    Returns
    -------
    dict
        ``w`` (suma 1), ``vp`` (suma ``n_features``), ``xv`` (curvatura
        global) y los datos de entrada.
    """
    X = np.asarray(X, dtype=float)
    n, p = X.shape

    w = (np.ones(n, dtype=float) if sample_weight is None
         else np.asarray(sample_weight, dtype=float).ravel().copy())
    if w.size != n:
        raise ValueError(f"sample_weight tiene {w.size} y X tiene {n} filas.")
    if np.any(w < 0):
        raise ValueError("sample_weight no puede ser negativo.")

    sw = w.sum()
    if sw <= 0:
        raise ValueError("La suma de sample_weight debe ser positiva.")
    w = w / sw                                    # w = w / sum(w)

    pf = (np.ones(p, dtype=float) if penalty_factor is None
          else np.asarray(penalty_factor, dtype=float).ravel().copy())
    if pf.size == 1:
        pf = np.full(p, float(pf[0]))
    if pf.size != p:
        raise ValueError(
            f"penalty_factor tiene {pf.size} elementos y X tiene {p} columnas.")
    if np.any(pf < 0):
        raise ValueError("penalty_factor no puede ser negativo.")

    spf = pf.sum()
    if spf <= 0:
        raise ValueError("La suma de penalty_factor debe ser positiva.")
    vp = pf * (p / spf)                           # vq = vq * ni / sum(vq)

    # xv(j) = 0.25 * dot_product(w, x(:,j)**2)     (newGLMnet_e.f90 L1838)
    xv = 0.25 * (X * X).T @ w

    return {"X": X, "w": w, "vp": vp, "xv": xv, "n": n, "p": p,
            "sum_pf": float(spf), "sum_w_pre": float(sw),
            # reg ANTES de la renormalizacion de glmnet. MaxNet usa
            # mean(reg) para construir lambda (maxnet.R L20), por lo que la
            # escala original debe conservarse.
            "reg_original": pf.copy()}


# -----------------------------------
# OBJETIVO
# -----------------------------------
def objective(X, y, beta, b0, lam, w=None, vp=None):
    """Valor exacto de ``F`` con pesos y ``vp`` ya normalizados.

    .. math:: F = \\sum_i w_i \\log(1 + e^{-y_i (x_i^\\top b + b_0)})
                  + \\lambda \\sum_j vp_j |b_j|

    Si ``w`` o ``vp`` se omiten se calculan con :func:`preparar`, de modo
    que la funcion es utilizable tanto internamente (valores ya
    normalizados) como en pruebas independientes.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    beta = np.asarray(beta, dtype=float).ravel()

    if w is None or vp is None:
        prep = preparar(X, None if w is None else w, None if vp is None else vp)
        w, vp = prep["w"], prep["vp"]

    # -log-likelihood de la bernoulli con y en {0,1}:
    #     -[ y log q + (1-y) log(1-q) ],  q = sigmoid(eta)
    # Equivale a log(1 + exp(-(2y-1) eta)). glmnet trabaja con y en {0,1}
    # y su deviance (dev.r L4417) es exactamente el doble de esta cantidad.
    # Usar -y*eta seria erroneo: con y=0 daria log(2) constante.
    eta = X @ beta + float(b0)
    q = _sigmoid(np.clip(eta, -500.0, 500.0))
    logq = np.where(y > 0.5, np.log(np.maximum(q, 1e-300)),
                    np.log(np.maximum(1.0 - q, 1e-300)))
    perdida = -np.sum(w * logq)
    penal = lam * np.sum(vp * np.abs(beta))
    return float(perdida + penal)


# -----------------------------------
# KKT INDEPENDIENTE
# -----------------------------------
def kkt_diagnostico(X, y, beta, b0, lam, w=None, vp=None, tol=1e-6):
    """Diagnostico KKT del objetivo realmente implementado.

    Con ``g_j = SUM_i w_i (y_i - q_i) X_ij`` (el opuesto del gradiente de
    la perdida), las condiciones de optimalidad son:

    * ``beta_j != 0``:  ``|g_j| == lam * vp_j``  y  ``sign(g_j) == sign(beta_j)``
    * ``beta_j == 0``:  ``|g_j| <= lam * vp_j``

    Como el objetivo es convexo, cumplirlas implica minimo global.

    Returns
    -------
    dict
        ``kkt_active`` (peor ``||g| - lam*vp| / (lam*vp)`` en activos),
        ``kkt_inactive`` (peor ``|g| / (lam*vp)`` en inactivos),
        ``kkt_max``, ``n_active``, ``n_inactive``, ``n_violations``,
        ``viol_active``, ``viol_inactive``.
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    beta = np.asarray(beta, dtype=float).ravel()

    if w is None or vp is None:
        prep = preparar(X, None if w is None else w, None if vp is None else vp)
        w, vp = prep["w"], prep["vp"]

    q = _sigmoid(np.clip(X @ beta + float(b0), -500.0, 500.0))
    # g_j = (1/S) SUM_i w_i (y_i - q_i) X_ij es el NEGATIVO del gradiente de
    # la perdida, y coincide con el residual r que usa el solver.
    g = X.T @ (w * (y - q))
    umbral = float(lam) * vp

    activo = beta != 0.0
    inactivo = ~activo

    if activo.any():
        rel = np.abs(np.abs(g[activo]) - umbral[activo]) / np.maximum(
            umbral[activo], 1e-300)
        signo_ok = bool(np.all(np.sign(g[activo]) == np.sign(beta[activo])))
        kkt_active = float(np.max(rel)) * (1.0 if signo_ok else 10.0)
        viol_active = int(np.sum(rel > tol)) + (0 if signo_ok else 1)
    else:
        kkt_active = 0.0
        viol_active = 0

    if inactivo.any():
        rel0 = np.abs(g[inactivo]) / np.maximum(umbral[inactivo], 1e-300)
        kkt_inactive = float(np.max(rel0))
        viol_inactive = int(np.sum(rel0 > 1.0 + tol))
    else:
        kkt_inactive = 0.0
        viol_inactive = 0

    # VIOLACION DE KKT, no magnitud. Una columna inactiva cumple KKT si
    # |g|/umbral <= 1, de modo que su ratio debe RESTARSE de 1; reportar el
    # ratio crudo (0.03) como si fuera una violacion confunde el diagnostico.
    viol_inact_metric = max(0.0, kkt_inactive - 1.0)

    return {
        # Error relativo de |g| frente al umbral en coeficientes activos.
        "kkt_active": kkt_active,
        # Ratio maximo |g|/umbral en coeficientes inactivos (<=1 cumple).
        "kkt_inactive_ratio": kkt_inactive,
        # Exceso sobre 1 en inactivos (0 = cumple).
        "kkt_inactive": viol_inact_metric,
        "kkt_max": max(kkt_active, viol_inact_metric),
        "n_active": int(activo.sum()),
        "n_inactive": int(inactivo.sum()),
        "viol_active": viol_active,
        "viol_inactive": viol_inactive,
        "n_violations": int(viol_active + viol_inactive),
    }


# -----------------------------------
# RESULTADO
# -----------------------------------
class L1Resultado:
    """Resultado del ajuste, con forma basica de estimador sklearn."""

    def __init__(self, beta, b0, n_iter, obj, kkt, lam, vp, xv, w, converged,
                 dlx_final):
        self.coef_ = np.asarray(beta, dtype=float).ravel()
        self.intercept_ = float(b0)
        self.n_iter_ = int(n_iter)
        self.objective_ = float(obj)
        self.kkt_ = kkt
        self.lambda_ = float(lam)
        self.vp_ = np.asarray(vp, dtype=float).ravel()
        self.xv_ = np.asarray(xv, dtype=float).ravel()
        self.w_ = np.asarray(w, dtype=float).ravel()
        self.converged_ = bool(converged)
        self.dlx_final_ = float(dlx_final)

    def predict_proba(self, X):
        """Probabilidad de presencia (logistica) para ``X``."""
        X = np.asarray(X, dtype=float)
        eta = np.clip(X @ self.coef_ + self.intercept_, -500.0, 500.0)
        return _sigmoid(eta)



# -----------------------------------
# SOLVER


# -----------------------------------
# TRAYECTORIA DE LAMBDA
# -----------------------------------
def ruta_lambda(n_presences, lambda_max=1e4, n_lambda=200):
    """Trayectoria de ``lambda`` tal como la construye ``maxnet.R``.

    ``maxnet.R`` usa ``10^seq(4,0,length.out=200) * mean(reg) * sum(p) /
    sum(weights)`` y glmnet renormaliza ``penalty.factor`` a ``sum = ni``
    (``vq = vq*ni/sum(vq)``, newGLMnet_e.f90 L1091). Al multiplicar ambos
    factores, ``mean(reg)`` se cancela exactamente y queda

    .. code::

        alfa_j = 10^s * (sum(p) / sum(w_original)) * reg_j

    donde ``sum(w_original)`` usa los pesos SIN normalizar (1 y 100), que
    es lo que hace ``maxnet.R``. La cancelacion se verifico numericamente.
    """
    s = np.linspace(np.log10(lambda_max), 0.0, int(n_lambda))
    return np.power(10.0, s)


class ResultadoTrayectoria:
    """Soluciones de la trayectoria completa de ``lambda``."""

    def __init__(self, **kw):
        for clave, valor in kw.items():
            setattr(self, clave, valor)

    def __len__(self):
        return len(self.lambdas_)

    def __repr__(self):  # pragma: no cover
        return ("ResultadoTrayectoria(n_lambda=%d, "
                "ultimo_kkt=%.2e)" % (len(self), self.kkt_path_[-1]["kkt_max"]))


def fit_glmnet_l1_path(
    X, y, penalty_factor, sample_weight=None, n_lambda=200, lambda_max=1e4,
    max_iter=100000, kkt_tol=1e-6, thresh=1e-7, kopt=0,
):
    """Trayectoria descendente de ``lambda`` con warm start.

    Reproduce ``spelnet2n`` de glmnet 1.7. MaxNet pasa ``lambda`` de forma
    explicita, asi que aplica la rama ``flmin >= 1`` (L1983): ``al = ulam``,
    y para L1 puro ``al1 = al`` y ``al2 = 0``.

    Por cada lambda descendente (newGLMnet_e.f90):

    1. ``q = sigmoid(X beta + b0)`` con el ``beta`` anterior (warm start);
       ``v = w q (1-q)``; ``r = w (y-q)``; ``xmz = sum(v)``  (L1826-1829)
    2. ``xv_k = sum_i v_i X_ik^2``                           (L1906)
    3. Regla fuerte: activo si ``|g_k| > tlam * vp_k``       (L1892, L2008)
    4. Barrido: ``u = g_k + beta_k xv_k``; ``a = |u| - al1 vp_k``;
       ``beta_k = sign(u) max(a,0) / xv_k``                (L1917-1924)
    5. Intercepto: ``b0 += sum(r) / xmz``                   (L1940-1944)

    El intercepto inicial es ``b0 = log(q0/(1-q0))`` con ``q0 = w'y``
    (L1803, L1814), NO cero.

    ``shr`` (la tolerancia real de glmnet) es ``NO DETERMINADA``: vale
    ``shri * dev0`` (L1862) y ``shri`` no aparece en las fuentes
    recuperadas. Se usa ``tol`` de forma directa y se documenta.

    Returns
    -------
    ResultadoTrayectoria
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    if y.size != X.shape[0]:
        raise ValueError("X e y deben tener el mismo numero de filas.")

    prep = preparar(X, sample_weight, penalty_factor)
    w, vp = prep["w"], prep["vp"]
    n, p = X.shape
    n_pres = int(np.count_nonzero(y == 1))
    if n_pres == 0:
        raise ValueError("Se requiere al menos una presencia.")

    w_orig_sum = (float(np.sum(np.asarray(sample_weight, dtype=float)))
                  if sample_weight is not None else float(n))
    # lambda = 10^s * mean(reg) * sum(p) / sum(weights)  (maxnet.R L20)
    # reg = penalty_factor * regmult; en esta API regmult se aplica
    # como factor de ``beta`` antes de la llamada (maxnet.R L17).
    reg = prep["reg_original"]
    base = float(reg.mean()) * n_pres / w_orig_sum
    lambdas = ruta_lambda(n_pres, lambda_max, n_lambda) * base

    q0 = min(max(float(w @ y), 1e-12), 1.0 - 1e-12)
    b0 = float(np.log(q0 / (1.0 - q0)))
    beta = np.zeros(p)

    # dev0 = devianza nula, exactamente como en lognet2n (L2041-2045):
    #     dev1 = -(bz*q0 + log(1-q0))
    #     dev0 = dev1 + SUM_i w_i [ y_i log(y_i) + (1-y_i) log(1-y_i) ]
    #     q0 = w'y ;  bz = log(q0/(1-q0))
    bz = float(np.log(q0 / (1.0 - q0)))
    dev1 = -(bz * q0 + np.log(1.0 - q0))
    dev0 = dev1
    for i in range(n):
        if y[i] > 0.0:
            dev0 += w[i] * y[i] * np.log(y[i])
        if y[i] < 1.0:
            dev0 += w[i] * (1.0 - y[i]) * np.log(1.0 - y[i])

    # shr = shri * dev0, con shri == thr == thresh de R (L2059).
    # glmnet.R pasa thresh=1e-7 por defecto; ese valor llega como el
    # parametro formal `shri` de lognet2n (el driver lo llama `thr`).
    # NO es una tolerancia absoluta: escala con la devianza nula.
    shr = float(thresh) * dev0

    # kopt: 0 => Newton-Raphson exacto (Hessian local), 1 => cota superior
    # 0.25*SUM w x^2. glmnet.R fija kopt=0 (HessianExact=TRUE).
    # Con kopt=0, xv se recalcula en cada lambda como SUM_i v_i X_ij^2
    # (L1936-1937); con kopt!=0 se usa 0.25*SUM w X^2 (L1855-1861).
    if kopt not in (0, 1):
        raise ValueError("kopt debe ser 0 o 1.")

    betas, intercepts, objs, kkts, iters, activos = [], [], [], [], [], []

    for ilm in range(n_lambda):
        al = float(lambdas[ilm])        # L1983
        al1 = al                        # al*bta, bta=1  (L1891)
        al2 = 0.0                       # al*omb, omb=0  (L1890)
        tlam = (2.0 * al - al)           # bta*(2*al-al0) (L1892)

        q = _sigmoid(np.clip(X @ beta + b0, -500.0, 500.0))
        v = w * q * (1.0 - q)
        r = w * (y - q)
        xmz = float(np.sum(v))
        if kopt == 0:
            # Newton-Raphson exacto (el que recomienda glmnet):
            #     xv(j) = dot_product(v, x(:,j)**2)            (L1936-1937)
            xv = v @ (X * X)
        else:
            # Newton-Raphson modificado (a veces mas rapido):
            #     xv(j) = 0.25 * dot_product(w, x(:,j)**2)      (L1855-1861)
            # glmnet.R fija kopt = 0 (HessianExact = TRUE, glmnet.R:44).
            xv = 0.25 * (X * X).T @ w

        g = X.T @ r
        ixx = np.abs(g) > (tlam * vp)   # regla fuerte (L2008)

        n_pas = 0
        for _ in range(int(max_iter)):
            n_pas += 1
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
                r_local -= d * v * X[:, k]   # r = r - d*v*x(:,k) (L2072)

            if xmz > 1e-300:
                d0 = float(np.sum(r_local)) / xmz
                if d0 != 0.0:
                    b0 += d0
                    paso0 = xmz * d0 * d0
                    if paso0 > dlx:
                        dlx = paso0
                    r_local -= d0 * v        # r = r - d*v        (L2086)

            r = r_local
            # L1946 / L1980: si dlx < shr el punto esta suficientemente
            # cerca y se sale del ciclo de coordenadas. La reentrada por
            # regla fuerte se evalua ENTRE lambdas (L2018-2029), no aqui.
            if dlx < shr:
                break

        # Reentrada entre lambdas (L1988-2029). Tras salir por dlx < shr:
        #   1. Se recalculan q, v, r y xmz con la solucion actual (L1990-2008).
        #   2. ix=1 si alguna variable de nin (ever-active) cambio mas que shr
        #      en el paso anterior: xv(k)*(b(k)-bs(k))**2 >= shr   (L2011-2014).
        #   3. Si ix==0, se reevalua la regla fuerte |g_k| > al1*vp_k sobre las
        #      columnas FUERA del conjunto activo y se reabre (L2018-2029).
        # Si no hay nada que reabrir, se avanza al siguiente lambda (L2030).
        q_re = _sigmoid(np.clip(X @ beta + b0, -500.0, 500.0))
        v_re = w * q_re * (1.0 - q_re)
        r_re = w * (y - q_re)
        xmz_re = float(np.sum(v_re))

        beta_previo = beta.copy()
        b0_previo = b0

        g_re = X.T @ r_re
        revisa = np.abs(g_re) > (al1 * vp)

        if revisa.any():
            # Se repite el ciclo de coordenadas con el residuo recalculado.
            ixx = revisa
            n_extra = 0
            while n_extra < int(max_iter):
                n_extra += 1
                q_c = _sigmoid(np.clip(X @ beta + b0, -500.0, 500.0))
                v_c = w * q_c * (1.0 - q_c)
                r_c = w * (y - q_c)
                xmz_c = float(np.sum(v_c))
                xv_c = v_c @ (X * X)

                dlx = 0.0
                r_local = r_c.copy()
                for k in np.flatnonzero(ixx):
                    gk = float(X[:, k] @ r_local)
                    bk = beta[k]
                    u = gk + xv_c[k] * bk
                    a = abs(u) - al1 * vp[k]
                    nuevo = 0.0
                    if a > 0.0:
                        sgnu = np.sign(u) if u != 0.0 else 1.0
                        nuevo = sgnu * a / (xv_c[k] + vp[k] * al2)
                    d = nuevo - bk
                    if d == 0.0:
                        continue
                    beta[k] = nuevo
                    paso = xv_c[k] * d * d
                    if paso > dlx:
                        dlx = paso
                    r_local -= d * v_c * X[:, k]
                if xmz_c > 1e-300:
                    d0 = float(np.sum(r_local)) / xmz_c
                    if d0 != 0.0:
                        b0 += d0
                        p0 = xmz_c * d0 * d0
                        if p0 > dlx:
                            dlx = p0
                        r_local -= d0 * v_c
                r_c = r_local
                if dlx < shr:
                    break
                g_now = X.T @ r_c
                nuevos = np.abs(g_now) > (al1 * vp)
                if not nuevos.any():
                    break
                ixx = ixx | nuevos
            n_pas += n_extra


        betas.append(beta.copy())
        intercepts.append(float(b0))
        iters.append(int(n_pas))
        activos.append(int(np.count_nonzero(beta)))
        objs.append(objective(X, y, beta, b0, al, w=w, vp=vp))
        kkts.append(kkt_diagnostico(X, y, beta, b0, al, w=w, vp=vp, tol=kkt_tol))

    return ResultadoTrayectoria(
        lambdas_=lambdas,
        coef_path_=np.asarray(betas, dtype=float),
        intercept_path_=np.asarray(intercepts, dtype=float),
        objective_path_=np.asarray(objs, dtype=float),
        kkt_path_=kkts,
        n_iter_path_=np.asarray(iters, dtype=int),
        n_active_path_=np.asarray(activos, dtype=int),
    )
