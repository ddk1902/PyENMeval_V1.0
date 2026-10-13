# -*- coding: utf-8 -*-
"""FASE 36.4 - Solver L1 tipo glmnet (coordinate descent) - modulo AISLADO.

Este modulo NO esta conectado con ``ENMevaluate`` ni ``MaxNetModel``. Es una
implementacion aislada y auditable del algoritmo de coordinate descent de
glmnet (binomial), construida a partir del codigo fuente de referencia
``glmnetpp`` (backend C++ de glmnet 4.1-x) instrumentado en la auditoria
previa, con evidencia R <-> Python procedente de las trazas de las FASES
14-28.

REFERENCIA DE CODIGO (glmnetpp, copia instrumentada de solo lectura)
--------------------------------------------------------------------
- estandarizacion : elnet_driver/standardize.hpp  LStandardize1 (intr=1, isd=1)
- gradiente       : elnet_point/internal/binomial_two_class.hpp L197-198
                    ``g_j = resid().dot(X.col(j))`` con X YA estandarizada
- residuo IRLS    : elnet_point/internal/binomial_base.hpp L389-399
                    ``q = sigma(eta)`` (con clamp), ``v = w*q*(1-q)``,
                    ``xv_sum = v.sum()``, ``r = w*(y-q)``
- init modelo nulo: binomial_base.hpp construct() L449-508
                    ``q0 = w.y``; ``b0 = log(q0/(1-q0))`` (offset nulo);
                    ``v = q0*(1-q0)*w``; ``r = w*(y-q0)``;
                    ``dev = -(b0*q0 + log(1-q0))``;
                    ``dev0 = dev + terminos y*log(y)`` (0 para binario);
                    ``thresh = thresh_usuario * dev0``
- tolerancia      : internal/base.hpp L295 ``has_converged() = dlx < thr``
- dlx             : internal/base.hpp L44-46 ``dlx = max(x_var*d^2, dlx)``
                    y L72-86 ``d = r_sum/var; intercept += d;
                    dlx = max(var*d^2, dlx); r -= d*v``
- regla fuerte    : internal/base.hpp L184-196
                    ``tlam = alpha*(2*lambda - prev_lambda)`` y L90-92
                    ``check_kkt = g > tlam * penalty``; L122-138:
                    ``strong_map[k] = strong_map[k] || check_kkt`` ->
                    el strong_map es PERSISTENTE entre lambdas.
- KKT reentrada   : binomial_base.hpp L410-431 update_irls_strong_set:
                    refresca |g| de las NO-fuertes y anade las que violan
                    ``|g| > alpha*lambda*vp``; si no hay violaciones ->
                    break (lambda terminado).
- paso/sweep      : elnet_point/base.hpp L33-113 (increment_passes,
                    coord_desc_reset, update de coordenadas, update_intercept,
                    cvg) y L194-235 (wls: full; si no converge, parciales
                    hasta converger, repite; irls: setup_wls -> wls ->
                    update_irls_invariants + update_irls_strong_set).
- peso            : w = wraw / sum(wraw)       (normalizacion de pesos)
- penalty factor  : vp = pf * p / sum(pf)       (reescalamiento glmnet)
- lambda          : secuencia log-espaciada; tlam fuerte con lambda previa

OBJETIVO MATEMATICO RESUELTO
----------------------------
Para el problema binario con matriz YA estandarizada ``Xs``:

    F(b0, beta) =  sum_i w_i * [ y_i*log(q_i) + (1-y_i)*log(1-q_i) ]^-1
                   (equiv.  -sum_i w_i*(y_i*eta_i - log(1+exp(eta_i)))  )
                 + lambda * sum_j vp_j * |beta_j|

con  eta_i = b0 + Xs_i . beta,  q_i = sigma(eta_i),  sum_i w_i = 1,
vp_j = pf_j * p / sum(pf).  El intercepto NO se penaliza. La descenso por
coordenadas usa el modelo cuadratico de Newton (pesos v = w*q*(1-q)):

    g_j  = Xs_j . r                 (r = w*(y-q))
    u    = g_j + xv_j * beta_j      (xv_j = sum_i v_i * Xs_ij^2)
    beta_j <- sign(u) * max(|u| - lambda*vp_j, 0) / (xv_j + lambda*(1-alpha)*vp_j)
    b0   <- b0 + sum(r) / sum(v)

que reproduce exactamente ``update_beta``/``update_intercept`` de la
referencia.  sklearn LogisticRegression NO se utiliza aqui.

EVIDENCIA R <-> PYTHON YA VALIDADA CON ESTE CODIGO (tests de la fase)
---------------------------------------------------------------------
- xm  : delta max 0.0          (referencia FASE 19 EXACTA)
- xs  : delta max 1.388e-16
- Xs  : delta max 5.329e-15    (X en memoria de R)
- r   : delta max 0.0          (resid_w de R)
- g   : delta max 1.301e-18
- vp  : delta max 0.0          (0.950540367242377 en k=0)
- tlam: delta max 0.0          (2*lambda - lambda_previa, lambdas 144 y 145)
- thr : 1.5051190541389378e-09 exacto (thresh=1e-7 * dev0)

LIMITES / NOT_CONFIRMED DE ESTA FASE
------------------------------------
- El origen del primer valor de la rejilla H (lambda[0] = 1.3813460799...)
  NO se ha reproducido: max|g|/vp sobre el estado nulo da
  1.8014574496814247e-03, distinto por un factor 766.79. El espaciado de
  la rejilla SI esta confirmado (razones exactas (1e-4)^(1/199)). La
  rejilla H se usa aqui como ENTRADA del experimento (procedencia de su
  lambda max: NOT_CONFIRMED).
- lambda.min.ratio del experimento H = 1e-4 aunque glmnet usa 1e-2 por
  defecto cuando nobs < nvars: procedencia: NOT_CONFIRMED.
- alpha < 1 (elastic net): no validado contra referencia -> NOT_CONFIRMED.
- penalty_factor = 0 (variable excluida): no validado -> NOT_CONFIRMED.
- min_prob/pmin del clamp de q: se asume 1e-16 (no ejercitado por el caso
  de referencia, |eta| ~ 6.16): NOT_CONFIRMED.
- limites de coeficientes (cl): se asumen (-inf, inf) (glmnet
  lower.limits/upper.limits por defecto); no ejercitado: NOT_CONFIRMED.
- Parada temprana del camino por fdev/deviance: NO implementada (glmnet
  no la aplica cuando el usuario provee lambda; flmin >= 1).
"""

from __future__ import annotations

from bisect import insort
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

__all__ = [
    "StandardizeResult",
    "NullState",
    "SweepRecord",
    "LambdaRecord",
    "MaxPassesError",
    "weighted_standardize",
    "compute_gradient",
    "compute_null_state",
    "compute_convergence_tolerance",
    "normalize_penalty_factors",
    "compute_lambda_max",
    "compute_lambda_max_post_m0",
    "make_lambda_sequence",
    "maxnet_default_weights",
    "make_maxnet_lambda_grid",
    "strong_threshold",
    "update_strong_map",
    "coordinate_update",
    "update_intercept",
    "convergence_check",
    "GlmnetL1CD",
]


# ---------------------------------------------------------------------------
# Registros de inspeccion
# ---------------------------------------------------------------------------
@dataclass
class StandardizeResult:
    """Resultado de weighted_standardize (LStandardize1 intr=1, isd=1)."""

    Xs: np.ndarray          # matriz centrada/escalada (o centrada si isd=False)
    xm: np.ndarray          # medias ponderadas
    xs: np.ndarray          # escalas ponderadas sqrt(sum w*(x-xm)^2); 1 si !isd
    xv: np.ndarray          # varianzas ponderadas (pre-escalado)
    ju: np.ndarray          # True si la columna NO es constante


@dataclass
class NullState:
    """Estado del modelo nulo (construct() de la referencia)."""

    b0: float
    q0: float
    v: np.ndarray            # new_weight = q0*(1-q0)*w
    r: np.ndarray            # resid = w*(y-q0)
    xmz: float               # sum(v) = q0*(1-q0)
    dev0: float              # nula deviance (thresh se escala por este)
    grad: np.ndarray         # gradiente nulo g = Xs.T @ r


@dataclass
class SweepRecord:
    """Registro de un barrido (sweep) completo o parcial."""

    lambda_index: int        # indice 0-based en la rejilla de lambdas
    sweep_id: int            # 1-based dentro de la lambda actual
    phase: str               # 'F' full, 'P' partial
    coords: List[int]        # coordenadas visitadas, en orden
    active_set: List[int]    # conjunto activo al terminar
    n_strong: int
    b0_before: float
    b0_after: float
    resid_sum: float         # sum(r) consumido por el intercepto
    new_weight_sum: float    # sum(v) consumido por el intercepto
    update_term: float       # d0 = resid_sum / new_weight_sum
    dlx: float
    dlx_coord_term: float    # max_k xv_k * d_k^2 dentro del barrido
    dlx_coord_k: int         # indice que aporta dlx_coord_term (-1 si ninguno)
    dlx_intercept_term: float  # xmz * d0^2
    max_coef_delta: float    # max |delta beta| en el barrido
    converged: bool          # dlx < tolerancia
    passes: int              # contador global de barridos tras este
    op_deltas: List[Tuple[int, float, float]] = field(default_factory=list)
    # (k, beta_before, beta_after) por visita

    @property
    def n_operations(self) -> int:
        return len(self.coords)

    @property
    def decision(self) -> str:
        return "STOP" if self.converged else "CONTINUE"


@dataclass
class LambdaRecord:
    """Registro de una lambda del camino (warm start incluido)."""

    lambda_index: int        # 0-based
    lam: float
    prev_lam: float
    alpha: float
    tlam: float              # umbral de la regla fuerte alpha*(2*lam - prev)
    strong_new: List[int]    # entradas nuevas por la regla fuerte inicial
    kkt_new: List[int]       # entradas nuevas por la reentrada KKT
    strong_count: int        # fuertes tras la regla inicial
    sweeps: List[SweepRecord]
    irls_cycles: int
    b0_final: float
    converged: bool          # lambda terminada por convergencia (no max_passes)
    beta_final: Optional[np.ndarray] = None  # snapshot de beta al cerrar la lambda


# ---------------------------------------------------------------------------
# Primitivas matematicas (cada una auditable por separado)
# ---------------------------------------------------------------------------
def _sigmoid_rows(fi: np.ndarray, fmin: float, fmax: float) -> np.ndarray:
    """sigma(fi) con clamp extremo: q=0 si fi<fmin, q=1 si fi>fmax.

    Equivale a binomial_base.hpp update_irls_invariants L389-394.
    """
    fi = np.asarray(fi, dtype=float)
    q = np.empty_like(fi)
    lo = fi < fmin
    hi = fi > fmax
    mid = ~(lo | hi)
    q[lo] = 0.0
    q[hi] = 1.0
    q[mid] = 1.0 / (1.0 + np.exp(-fi[mid]))
    return q


def weighted_standardize(
    X: np.ndarray,
    w: np.ndarray,
    intr: bool = True,
    isd: bool = True,
) -> StandardizeResult:
    """Estandarizacion ponderada literal ``LStandardize1`` (intr/isd).

    Para cada columna no constante (ju[j]):

        xm_j = sum_i w_i * X_ij                 (media ponderada)
        xc   = X - xm
        xv_j = sum_i w_i * xc_ij^2               (varianza ponderada)
        xs_j = sqrt(xv_j)                       (si isd)
        Xs_j = xc / xs                          (si isd; si no, xc)

    Columnas constantes: xm = X[0,j] (intr) y la salida queda en 0.
    NO se usa numpy.std ni sklearn.StandardScaler: bucles y productos
    explicitos para poder auditarlos (evidencia FASE 19: delta 0 / 1.388e-16).
    """
    X = np.asarray(X, dtype=float)
    w = np.asarray(w, dtype=float)
    n, p = X.shape
    if w.size != n:
        raise ValueError(f"weights tiene {w.size} filas y X tiene {n}.")
    if np.any(w < 0.0):
        raise ValueError("weights no puede ser negativo.")

    ju = np.array([bool((X[1:, j] != X[0, j]).any()) for j in range(p)])
    xm = np.zeros(p, dtype=float)
    xs = np.ones(p, dtype=float)
    xv = np.zeros(p, dtype=float)
    Xs = np.zeros((n, p), dtype=float)

    if intr:
        for j in range(p):
            if not ju[j]:
                xm[j] = X[0, j]
                xs[j] = 1.0
                xv[j] = 0.0
                continue
            s = 0.0
            for i in range(n):
                s += w[i] * X[i, j]
            xm[j] = s
            xc = X[:, j] - s
            vv = 0.0
            for i in range(n):
                vv += w[i] * xc[i] * xc[i]
            xv[j] = vv
            if isd:
                xs[j] = float(np.sqrt(vv))
                Xs[:, j] = xc / xs[j]
            else:
                xs[j] = 1.0
                Xs[:, j] = xc
    else:
        for j in range(p):
            if not ju[j]:
                continue
            if isd:
                m = 0.0
                vc = 0.0
                for i in range(n):
                    m += w[i] * X[i, j]
                    vc += w[i] * X[i, j] * X[i, j]
                vv = vc - m * m
                xv[j] = vv
                xs[j] = float(np.sqrt(vv))
                Xs[:, j] = X[:, j] / xs[j]
            else:
                xv[j] = 0.0
                Xs[:, j] = X[:, j]
    return StandardizeResult(Xs=Xs, xm=xm, xs=xs, xv=xv, ju=ju)


def compute_gradient(Xs: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Gradiente ``g_j = dot(Xs[:, j], r)`` sobre la matriz estandarizada.

    NO usar X_raw.T @ r (divergencia auditada: ratio 1/xs por columna).
    """
    Xs = np.asarray(Xs, dtype=float)
    r = np.asarray(r, dtype=float)
    return Xs.T @ r


def normalize_penalty_factors(penalty_factor: np.ndarray, p: int) -> np.ndarray:
    """Reescala el penalty factor: ``vp = pf * p / sum(pf)``.

    Evidencia: con pf[0]=0.0625 (H) y sum(pf)=12.88740638710443 se obtiene
    vp[0] = 0.950540367242377, exactamente el ``penalty`` de la traza R.
    """
    pf = np.asarray(penalty_factor, dtype=float).ravel()
    if pf.size != p:
        raise ValueError(f"penalty_factor tiene {pf.size} elementos y p={p}.")
    if np.any(pf < 0.0):
        raise ValueError("penalty_factor no puede ser negativo.")
    total = pf.sum()
    if total <= 0.0:
        raise ValueError("penalty_factor debe sumar un valor positivo.")
    return pf * (p / total)


def compute_lambda_max(
    g: np.ndarray,
    vp: np.ndarray,
    ju: Optional[np.ndarray] = None,
    alpha: float = 1.0,
) -> float:
    """``lambda_max = max_j |g_j| / vp_j / max(alpha, 1e-3)``.

    Formula de la referencia (elnet_path/base.hpp initialize_point L275-279)
    para el arranque automatico del camino.

    IMPORTANTE (FASE 36.5-C21/C22): la FORMULA es correcta, pero el gradiente
    ``g`` que se le pasa determina el valor. ``glmnet`` 4.1.10 evalua este
    maximo con el gradiente POSTERIOR al paso ``m=0`` (``alm = big``), donde
    las columnas con ``vp=0`` ya fueron ajustadas sin penalizacion; NO con el
    gradiente del modelo nulo (solo intercepto). Con columnas libres
    (``penalty.factor = 0``) el gradiente nulo diverge de ``glmnet`` entre
    0.32 y 0.59 de error relativo.

    Usar :func:`compute_lambda_max_post_m0` para reproducir el comportamiento
    de ``glmnet``; esta primitiva se conserva intacta (y sigue siendo la
    formula de referencia) para llamadores que ya proveen el gradiente
    correcto.
    """
    g = np.asarray(g, dtype=float)
    vp = np.asarray(vp, dtype=float)
    mask = np.abs(vp) > 0.0
    if ju is not None:
        mask &= np.asarray(ju, dtype=bool)
        mask &= vp > 0.0
    cand = np.abs(g[mask]) / vp[mask]
    if cand.size == 0:
        raise ValueError("sin variables elegibles para lambda_max.")
    return float(cand.max() / max(alpha, 1e-3))


# ``big`` de glmnet: valor de lambda del paso m=0 (glmnet.control.R L48).
# Con l1 = alm*alpha tan grande toda coordenada penalizada se lleva a 0 por
# soft-threshold, mientras las de vp=0 quedan sin penalizacion.
GLMNET_BIG_LAMBDA = 9.9e35


def compute_lambda_max_post_m0(
    X: np.ndarray,
    y: np.ndarray,
    sample_weight: Optional[np.ndarray] = None,
    penalty_factor: Optional[np.ndarray] = None,
    alpha: float = 1.0,
    thresh: float = 1e-7,
    standardize: bool = False,
    intercept: bool = True,
    max_passes: int = 100000,
    pmin: float = 1e-16,
) -> Tuple[float, dict]:
    """``lambda_max`` de glmnet 4.1.10: gradiente POSTERIOR al paso ``m=0``.

    Corrige la divergencia auditada en FASE 36.5-C17/C21 (rel 0.32-0.59 en los
    casos con ``penalty.factor = 0`` efectivo). Evidencia C21: copia aislada e
    instrumentada de ``glmnet`` 4.1.10, bitwise-identica a la original en
    lambda/beta/a0 para los 3 casos focales y dos umbrales.

    Secuencia operativa (equivalencia con ``elnet_path/base.hpp``
    ``initialize_point`` L260-273 + ``elnet_point`` m=0):

    1. ``w = wraw/sum(wraw)`` y ``vp = pf*p/sum(pf)`` (convencion del solver).
    2. ``Xs`` = matriz interna del solver (centrada por medias ponderadas;
       ademas escalada si ``standardize``). Es la matriz sobre la que ``glmnet``
       evalula el gradiente, NO ``X`` cruda.
    3. Paso ``m=0``: se ajusta el camino con la lambda ``big`` de ``glmnet``.
       Las coordenadas penalizadas quedan en 0 y las de ``vp=0`` se ajustan
       libremente por coordinate descent (misma mecanica que ``glmnet``; NO es
       una aproximacion de Newton).
    4. ``g_j = dot(Xs[:,j], r)`` con ``r`` residual de ese estado.
    5. ``lambda_max = max_j |g_j|/vp_j / max(alpha,1e-3)`` sobre ``vp_j > 0``
       (las columnas libres quedan excluidas del maximo, igual que en
       ``glmnet``: ``initialize_point`` salta ``ju==0`` y ``vp<=0``).

    Parameters
    ----------
    standardize : default ``False``
        Debe coincidir con el modo con el que se ajustara el camino, porque
        determina la matriz interna sobre la que se evalua el gradiente.
        Las 22 referencias R de C17 se generaron con ``standardize=FALSE``.

    Returns
    -------
    (lambda_max, diagnostics)
    """
    X = np.asarray(X, dtype=float)
    y = np.asarray(y, dtype=float).ravel()
    n, p = X.shape
    if y.size != n:
        raise ValueError(f"y tiene {y.size} y X tiene {n} filas.")
    if sample_weight is None:
        w = np.full(n, 1.0 / n, dtype=float)
    else:
        wraw = np.asarray(sample_weight, dtype=float).ravel()
        if wraw.size != n:
            raise ValueError("sample_weight con tamano incorrecto.")
        w = wraw / wraw.sum()
    pf = np.ones(p, dtype=float) if penalty_factor is None else np.asarray(
        penalty_factor, dtype=float).ravel()
    vp = normalize_penalty_factors(pf, p)

    solver = GlmnetL1CD(alpha=alpha, thresh=thresh, standardize=standardize,
                        intercept=intercept, max_passes=max_passes, pmin=pmin)
    solver.fit(X, y, [GLMNET_BIG_LAMBDA], sample_weight=w, penalty_factor=pf)

    g = compute_gradient(solver.standardization_.Xs, solver.residual_)
    lambda_max = compute_lambda_max(g, vp, solver.standardization_.ju, alpha=alpha)

    diagnostics = {
        "n_passes_m0": int(solver.passes_),
        "converged_m0": bool(solver.converged_),
        "intercept_m0": float(solver.intercept_),
        "free_indices": [int(j) for j in np.flatnonzero(vp <= 0.0)],
        "free_coef_m0": {int(j): float(solver.coef_[j])
                         for j in np.flatnonzero(vp <= 0.0)},
        "big_lambda": GLMNET_BIG_LAMBDA,
        "gradient_argmax": int(np.flatnonzero(
            (np.abs(g) / np.where(vp > 0, vp, np.inf)) ==
            (np.abs(g) / np.where(vp > 0, vp, np.inf)).max())[0]),
        "n_penalized": int((vp > 0).sum()),
    }
    return float(lambda_max), diagnostics


def make_lambda_sequence(
    lambda_max: float,
    nlambda: int,
    lambda_min_ratio: float,
) -> np.ndarray:
    """Secuencia log-espaciada ``exp(seq(log(max), log(max*ratio), length))``.

    Verificado contra la rejilla H: razones exactas (1e-4)^(1/199) hasta el
    ulp y ratio final exacto 1e-4.
    """
    if nlambda < 2:
        raise ValueError("nlambda >= 2 requerido.")
    if not (0.0 < lambda_min_ratio < 1.0):
        raise ValueError("lambda_min_ratio debe estar en (0, 1).")
    if lambda_max <= 0.0:
        raise ValueError("lambda_max debe ser positivo.")
    logs = np.log(lambda_max) + np.arange(nlambda) * (
        np.log(lambda_max * lambda_min_ratio) - np.log(lambda_max)
    ) / (nlambda - 1)
    return np.exp(logs)


def maxnet_default_weights(p: np.ndarray, background_ratio: float = 100.0) -> np.ndarray:
    """Pesos por defecto de maxnet: ``w = p + (1 - p) * background_ratio``.

    Fuente original maxnet 0.1.4 (auditoria phase36_5_b2): presencia pesa 1,
    background pesa ``background_ratio`` (100 por defecto -> ratio 100:1).
    Devuelve un vector del mismo tamano que ``p`` (NO normalizado).
    """
    p = np.asarray(p, dtype=float).ravel()
    if p.size == 0:
        raise ValueError("p no puede estar vacio.")
    if not np.all(np.isin(p, (0.0, 1.0))):
        raise ValueError("p debe ser binario en {0, 1} (presencia/background).")
    if background_ratio <= 0.0:
        raise ValueError("background_ratio debe ser positivo.")
    return p + (1.0 - p) * float(background_ratio)


def make_maxnet_lambda_grid(
    penalty_factor: np.ndarray,
    p: np.ndarray,
    weights: Optional[np.ndarray] = None,
    nlambda: int = 200,
) -> np.ndarray:
    """Rejilla lambda explicita original de maxnet 0.1.4.

    Fuente original (auditoria phase36_5_b2, recuperada del paquete R
    instalado)::

        lambda = 10^(seq(4, 0, length.out = nlambda)) * sum(reg)/length(reg)
                 * sum(p)/sum(weights)

    - ``reg`` = penalty.factor (regfun*regmult); entra CRUDO: NO se normaliza
      por p en esta capa (la escala usa ``mean(reg)``).
    - ``weights`` por defecto = ``maxnet_default_weights(p)`` = p+(1-p)*100.
    - ``p`` = vector binario de presencia/background {0, 1}.

    Reproduce H_lambda.csv de forma BIT-EXACTA (diferencia relativa maxima 0.0)
    con reg=H_reg.csv, p=H_p.csv y los pesos por defecto (ver
    tests/test_phase36_5_b_lambda_policy.py).

    Devuelve la rejilla DESCENDENTE (1e4*escala -> 1e0*escala), requisito del
    solver GlmnetL1CD.fit. El ULTIMO valor es el lambda minimo (modelo que
    maxnet reporta como "columna nlambda").
    """
    reg = np.asarray(penalty_factor, dtype=float).ravel()
    if reg.size == 0:
        raise ValueError("penalty.factor (reg) no puede estar vacio.")
    if np.any(reg < 0.0):
        raise ValueError("penalty.factor (reg) no puede ser negativo.")
    p = np.asarray(p, dtype=float).ravel()
    if p.size == 0:
        raise ValueError("p (presencia) no puede estar vacio.")
    if not np.all(np.isin(p, (0.0, 1.0))):
        raise ValueError("p debe ser binario en {0, 1} (presencia/background).")
    if nlambda < 2:
        raise ValueError("nlambda >= 2 requerido.")
    if weights is None:
        weights = maxnet_default_weights(p)
    else:
        weights = np.asarray(weights, dtype=float).ravel()
    if weights.size != p.size:
        raise ValueError("weights y p deben tener el mismo tamano.")
    sum_w = float(weights.sum())
    if sum_w <= 0.0:
        raise ValueError("sum(weights) debe ser positivo.")
    mean_reg = float(reg.mean())  # sum(reg)/length(reg)
    scale = mean_reg * (float(p.sum()) / sum_w)
    geometric = 10.0 ** np.linspace(4.0, 0.0, int(nlambda))
    return geometric * scale


def strong_threshold(alpha: float, lam: float, prev_lam: float) -> float:
    """Umbral de la regla fuerte: ``tlam = alpha * (2*lam - prev_lam)``.

    Referencia: internal/base.hpp L193/L218 ``tlam = beta * (2*lmda - prev)``.
    Evidencia: tlam(lambda=144) = 0.00175733470146202 y
    tlam(lambda=145) = 0.0016778532847205937, delta 0.0 vs la traza R.
    Para la primera lambda (prev_lda=0) da 2*alpha*lambda.
    """
    return float(alpha * (2.0 * lam - prev_lam))


def update_strong_map(
    strong_map: np.ndarray,
    g_abs: np.ndarray,
    vp: np.ndarray,
    tlam: float,
    excluded: np.ndarray,
) -> List[int]:
    """Actualiza el strong_map PERSISTENTE con la regla fuerte/KKT.

    Semantica exacta de compute_strong_map (internal/base.hpp L122-138):
    para cada k NO excluido y NO ya fuerte:

        si g_abs[k] > tlam * vp[k]:  strong_map[k] = True

    El mapa NUNCA se reconstruye desde cero: se hereda entre lambdas
    (evidencia: lambda144 -> 18 fuertes; lambda145 -> 31 = 18 + 13;
    reconstruirlo en lambda145 daria solo las 13 nuevas).
    Devuelve la lista de indices que pasaron a ser fuertes en esta llamada
    (los ya fuertes se saltan y no se reevaluan).
    """
    strong_map = np.asarray(strong_map, dtype=bool)
    g_abs = np.asarray(g_abs, dtype=float)
    vp = np.asarray(vp, dtype=float)
    excluded = np.asarray(excluded, dtype=bool)
    newly: List[int] = []
    for k in range(g_abs.size):
        if strong_map[k] or excluded[k]:
            continue
        if g_abs[k] > tlam * vp[k]:
            strong_map[k] = True
            newly.append(k)
    return newly


def coordinate_update(
    g_k: float,
    xv_k: float,
    beta_k: float,
    l1_regul: float,
    penalty_k: float,
    l2_regul: float = 0.0,
    lower: float = -np.inf,
    upper: float = np.inf,
) -> float:
    """Actualizacion de una coordenada (update_beta, base.hpp L50-68).

        u = g_k + xv_k * beta_k
        v = |u| - penalty_k * l1_regul
        beta_nuevo = 0                      si v <= 0
        beta_nuevo = clip(copysign(v,u) / (xv_k + penalty_k*l2_regul))

    Con alfa=1 el l2_regul es 0. Los limites (lower, upper) replican el
    clamp ``cl`` de glmnet (por defecto infinitos; NOT_CONFIRMED y no
    ejercitados en el caso de referencia).
    """
    u = g_k + xv_k * beta_k
    v = abs(u) - penalty_k * l1_regul
    if v <= 0.0:
        return 0.0
    sign = 1.0 if u >= 0.0 else -1.0
    a = sign * v / (xv_k + penalty_k * l2_regul)
    return float(min(max(a, lower), upper))


def update_intercept(
    intercept: float,
    dlx: float,
    r_sum: float,
    new_weight_sum: float,
    has_intercept: bool = True,
) -> Tuple[float, float, float]:
    """Actualizacion del intercepto (base.hpp L72-86 + L396-398).

        d = r_sum / new_weight_sum          (si hay intercepto)
        intercept += d
        dlx = max(new_weight_sum * d^2, dlx)
        r  -= d * v                          (residuo trabajado)

    Evidencia lambda145 sweep1: r_sum=-8.1315162936412833e-20,
    new_weight_sum=0.0020964268060165245, d=-3.8787503910485626e-17
    (delta 0.0 vs la traza R); el termino xmz*d^2 = 3.154e-36.
    """
    d = r_sum / new_weight_sum if (has_intercept and new_weight_sum) else 0.0
    if d:
        intercept += d
        dlx = max(new_weight_sum * d * d, dlx)
    return intercept, dlx, d


def convergence_check(dlx: float, tolerance: float) -> bool:
    """``has_converged(): dlx < thr`` (internal/base.hpp L295)."""
    return bool(dlx < tolerance)


def compute_null_state(
    Xs: np.ndarray,
    y: np.ndarray,
    w: np.ndarray,
    has_intercept: bool = True,
) -> NullState:
    """Estado nulo exacto de ``construct()`` (binomial_base.hpp L449-508).

    Con intercepto (``has_intercept=True``, comportamiento original):

        q0  = w . y
        b0  = log(q0 / (1-q0))                (offset nulo)
        v   = q0*(1-q0) * w
        r   = w * (y - q0)
        xmz = q0*(1-q0)
        dev = -(b0*q0 + log(1-q0))
        dev0 = dev + sum(w*y*log(y) + w*(1-y)*log(1-y))   (0 si y binario)
        g   = Xs . r

    Sin intercepto (``has_intercept=False``, FASE 36.5-C13; R glmnet 4.1.10
    ``construct()`` L457-470):

        q0  = 0.5
        b0  = 0.0                             (sin offset; a0 no existe)
        v   = 0.25 * w
        r   = w * (y - 0.5)
        xmz = 0.25
        dev = -log(1-0.5) = log 2
        dev0 = dev + sum(...)                  (igual que con intercepto)
        g   = Xs . r
    """
    Xs = np.asarray(Xs, dtype=float)
    y = np.asarray(y, dtype=float)
    w = np.asarray(w, dtype=float)
    q0 = float(w @ y)
    if not (0.0 < q0 < 1.0):
        raise ValueError(f"q0={q0} fuera de (0,1); ver min_prob.")
    if has_intercept:
        b0 = float(np.log(q0 / (1.0 - q0)))
    else:
        # Sin intercepto: q0 = 0.5 (probabilidad nula simetrica) y b0 = 0.0.
        q0 = 0.5
        b0 = 0.0
    vi = q0 * (1.0 - q0)
    v = vi * w
    r = w * (y - q0)
    xmz = vi
    dev = -(b0 * q0 + np.log(1.0 - q0))
    dev0 = float(dev)
    for i in range(y.size):
        if y[i] > 0.0:
            dev0 += w[i] * y[i] * np.log(y[i])
        if y[i] < 1.0:
            dev0 += w[i] * (1.0 - y[i]) * np.log(1.0 - y[i])
    g = compute_gradient(Xs, r)
    return NullState(b0=b0, q0=q0, v=v, r=r, xmz=xmz, dev0=dev0, grad=g)


def compute_convergence_tolerance(user_thresh: float, dev0: float) -> float:
    """``thr = user_thresh * dev0`` (binomial_base.hpp L503 set_thresh).

    Evidencia: 1e-7 * 0.015051190541389379 = 1.5051190541389378e-09,
    exactamente el convergence_tolerance de la traza R (lambda 144/145).
    """
    return float(user_thresh * dev0)


class MaxPassesError(RuntimeError):
    """Se alcanzo max_passes (equivalente a jerr = maxit alcanzado)."""


# ---------------------------------------------------------------------------
# Solver: orquestacion del camino con warm start (modulo aislado)
# ---------------------------------------------------------------------------
class GlmnetL1CD:
    """Coordinate descent L1 binario con warm start entre lambdas.

    La instancia mantiene TODO el estado entre lambdas (warm start):
    coeficientes, intercepto, residuo/pesos IRLS, ``strong_map`` persistente,
    conjunto activo, gradiente absoluto y contador de barridos.

    Atributos de inspeccion post-fit
    --------------------------------
    intercept_            : b0 final
    coef_                 : beta final (vector de p)
    standardization_      : StandardizeResult (xm, xs, ju, Xs)
    weights_              : w normalizado (suma 1)
    penalty_vp_           : vp normalizado (suma p)
    gradient_             : |gradiente| absoluto almacenado (abs_grad)
    residual_             : r = w*(y-q) del estado actual
    strong_map_           : mapa fuerte persistente (bool[p])
    active_               : conjunto activo (indices ordenados)
    tolerance_            : thr = thresh * dev0
    dev0_                 : nula deviance
    passes_               : barridos globales emitidos
    converged_            : True si todas las lambdas terminaron por dlx<thr
    lambda_records_       : List[LambdaRecord] con sweeps, dlx, b0, fases...
    """

    def __init__(
        self,
        alpha: float = 1.0,
        thresh: float = 1e-7,
        standardize: bool = True,
        intercept: bool = True,
        max_passes: int = 100000,
        pmin: float = 1e-16,
    ) -> None:
        if not (0.0 < alpha <= 1.0):
            raise ValueError("alpha debe estar en (0, 1].")
        if thresh <= 0.0:
            raise ValueError("thresh debe ser positivo.")
        self.alpha = float(alpha)
        self.thresh = float(thresh)
        self.standardize = bool(standardize)
        self.intercept = bool(intercept)
        self.max_passes = int(max_passes)
        self.pmin = float(pmin)

    # -- estado interno ----------------------------------------------------
    def _setup_wls(self) -> None:
        """Snapshot bs (set_activos) y xv con los pesos IRLS actuales.

        Equivale a setup_wls (binomial_two_class.hpp L96-127): guarda
        beta/intercepto y recalcula ``xv_j = sum_i v_i * Xs_ij^2`` para las
        columnas FUERTES.
        """
        self._bs = self._beta.copy()
        self._bs0 = self._b0
        strong = np.flatnonzero(self._strong_map)
        self._xv = np.zeros(self._p, dtype=float)
        Xs = self._Xs
        v = self._v
        for k in strong:
            col = Xs[:, k]
            self._xv[k] = float(v @ (col * col))

    def _fit_pass(self, lambda_index: int, full: bool) -> Tuple[SweepRecord, bool]:
        """Un barrido completo (F, sobre fuertes) o parcial (P, sobre activos).

        Reproduce el orden de elnet_point/base.hpp fit(): increment_passes,
        coord_desc_reset, visitas en orden creciente, update_intercept, cvg.
        """
        self._passes += 1
        dlx = 0.0
        dlx_coord = 0.0
        dlx_coord_k = -1
        max_delta = 0.0
        if full:
            coords = [int(k) for k in np.flatnonzero(self._strong_map)]
        else:
            coords = list(self._active)
        active_at_start = list(self._active)
        b0_before = self._b0
        op_deltas: List[Tuple[int, float, float]] = []
        Xs = self._Xs
        r = self._r
        v = self._v
        beta = self._beta
        xv = self._xv
        l1 = self._l1
        l2 = self._l2
        vp = self._vp
        for k in coords:
            g_k = float(r @ Xs[:, k])
            beta_before = beta[k]
            new_beta = coordinate_update(
                g_k, xv[k], beta_before, l1, vp[k], l2
            )
            op_deltas.append((k, beta_before, new_beta))
            if new_beta == beta_before:
                continue
            if full and not self._active_mask[k]:
                self._active_mask[k] = True
                # C8: preserve insertion order of the active set (ia_ in glmnet
                # 4.1.10). Coordinates are appended on first activation and the
                # list only ever grows, so persistence across lambdas is kept and
                # duplicates are prevented by the _active_mask guard above.
                # Full sweeps stay sorted (np.flatnonzero on strong_map), so this
                # only changes partial-sweep traversal order, matching R's P phase.
                self._active.append(k)
            d = new_beta - beta_before
            beta[k] = new_beta
            term = xv[k] * d * d
            if term > dlx_coord:
                dlx_coord = term
                dlx_coord_k = k
            dlx = max(term, dlx)
            if abs(d) > max_delta:
                max_delta = abs(d)
            r -= d * v * Xs[:, k]
        r_sum = float(r.sum())
        self._b0, dlx, d0 = update_intercept(
            self._b0, dlx, r_sum, self._xmz, self.intercept
        )
        dlx_intercept = self._xmz * d0 * d0 if d0 else 0.0
        if d0:
            r -= d0 * v
        converged = convergence_check(dlx, self._tolerance)
        if not converged and self._passes >= self.max_passes:
            raise MaxPassesError(
                f"max_passes={self.max_passes} alcanzado en lambda m={lambda_index}"
            )
        rec = SweepRecord(
            lambda_index=lambda_index,
            sweep_id=len(self._current_records) + 1,
            phase="F" if full else "P",
            coords=coords,
            active_set=active_at_start,
            n_strong=int(self._strong_map.sum()),
            b0_before=b0_before,
            b0_after=self._b0,
            resid_sum=r_sum,
            new_weight_sum=self._xmz,
            update_term=d0,
            dlx=dlx,
            dlx_coord_term=dlx_coord,
            dlx_coord_k=dlx_coord_k,
            dlx_intercept_term=dlx_intercept,
            max_coef_delta=max_delta,
            converged=converged,
            passes=self._passes,
            op_deltas=op_deltas,
        )
        self._current_records.append(rec)
        return rec, converged

    def _wls(self, lambda_index: int) -> None:
        """Bucle WLS: full; si no converge, parciales hasta converger; repite."""
        while True:
            _, converged = self._fit_pass(lambda_index, full=True)
            if converged:
                break
            while True:
                _, converged = self._fit_pass(lambda_index, full=False)
                if converged:
                    break

    def _update_irls_invariants(self) -> bool:
        """Recalcula q, v=sum(w*q*(1-q)), xmz y r=w*(y-q) desde eta.

        Equivale a update_irls_invariants (binomial_base.hpp L369-404).
        Devuelve False si la varianza total es demasiado pequena.
        """
        beta = self._beta
        eta = np.full(self._n, self._b0, dtype=float)
        if self._active:
            idx = np.asarray(self._active, dtype=int)
            eta += self._Xs[:, idx] @ beta[idx]
        q = _sigmoid_rows(eta, self._fmin, self._fmax)
        v = self._w * q * (1.0 - q)
        xmz = float(v.sum())
        if xmz <= 0.0:
            return False
        r = self._w * (self._y - q)
        self._q, self._v, self._xmz, self._r = q, v, xmz, r
        return True

    def _has_converged_irls(self) -> bool:
        """``has_converged_irls`` (internal/base.hpp L470-483).

        Compara el movimiento desde el snapshot bs: intercepto
        ``xmz*(b0-bs0)^2`` y, sobre los ACTIVOS, ``xv_k*(b_k-bs_k)^2``.
        """
        diff0 = self._b0 - self._bs0
        if self._xmz * diff0 * diff0 > self._tolerance:
            return False
        for k in self._active:
            d = self._beta[k] - self._bs[k]
            if self._xv[k] * d * d > self._tolerance:
                return False
        return True

    def _update_irls_strong_set(self, l1: float, kkt_new: List[int]) -> bool:
        """Refresca |g| de las no-fuertes, anade violaciones KKT.

        Equivale a update_irls_strong_set (binomial_base.hpp L410-431):
        si la solucion NO ha convergido -> False (otro ciclo IRLS);
        si ha convergido y no hay violaciones de ``|g| > l1*vp`` -> True
        (lambda terminada); si ha convergido y HAY violaciones -> False
        (reentrada con las variables anadidas al strong_map).
        """
        if not self._has_converged_irls():
            return False
        # refresca |g| SOLO de las no-fuertes/no-excluidas (skip_f de la
        # referencia); los valores de las fuertes quedan congelados.
        Xs = self._Xs
        r = self._r
        refresh = self._ju & ~self._strong_map
        grad = np.abs(Xs.T @ r)
        self._abs_grad = np.where(refresh, grad, self._abs_grad)
        excluded = ~self._ju
        newly = update_strong_map(
            self._strong_map, self._abs_grad, self._vp, l1, excluded
        )
        if newly:
            kkt_new.extend(newly)
            return False
        return True

    # -- camino completo ---------------------------------------------------
    def fit(
        self,
        X: np.ndarray,
        y: np.ndarray,
        lambdas: Sequence[float],
        sample_weight: Optional[np.ndarray] = None,
        penalty_factor: Optional[np.ndarray] = None,
    ) -> "GlmnetL1CD":
        """Ajusta el camino L1 con warm start sobre la rejilla ``lambdas``.

        Parameters
        ----------
        X : (n, p) matriz CRUDA (se estandariza internamente si standardize).
        y : (n,) binario en {0, 1}.
        lambdas : secuencia ordenada descendente de lambdas (entrada).
        sample_weight : pesos crudos w_i; se normalizan ``w = wraw/sum(wraw)``.
        penalty_factor : pf crudos; se normalizan ``vp = pf*p/sum(pf)``.
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float).ravel()
        n, p = X.shape
        if y.size != n:
            raise ValueError(f"y tiene {y.size} y X tiene {n} filas.")
        if not np.all(np.isin(y, (0.0, 1.0))):
            raise ValueError("y debe ser binario en {0, 1} (dos clases).")
        lambdas = np.asarray(lambdas, dtype=float).ravel()
        if lambdas.size == 0:
            raise ValueError("lambdas no puede ser vacio.")
        if np.any(lambdas <= 0.0) or np.any(np.diff(lambdas) > 0.0):
            raise ValueError("lambdas debe ser positivo y ordenado descendente.")

        # pesos: w = wraw / sum(wraw)     (documentado en el docstring)
        if sample_weight is None:
            w = np.full(n, 1.0 / n, dtype=float)
        else:
            wraw = np.asarray(sample_weight, dtype=float).ravel()
            if wraw.size != n:
                raise ValueError("sample_weight con tamano incorrecto.")
            if np.any(wraw < 0.0) or wraw.sum() <= 0.0:
                raise ValueError("sample_weight invalido.")
            w = wraw / wraw.sum()

        # penalty factors: vp = pf * p / sum(pf)
        pf = np.ones(p, dtype=float) if penalty_factor is None else penalty_factor
        vp = normalize_penalty_factors(pf, p)

        # estandarizacion y estado nulo
        std = weighted_standardize(X, w, intr=self.intercept, isd=self.standardize)
        # FASE 36.5-C13: el estado nulo depende del modo de intercepto. Con
        # intercept=False, R glmnet 4.1.10 usa q0=0.5 y b0=0.0 para que eta
        # no contenga ningun offset constante (construct() L457-470).
        null = compute_null_state(std.Xs, y, w, has_intercept=self.intercept)

        self._n, self._p = n, p
        self._Xs = std.Xs
        self._y = y
        self._w = w
        self._vp = vp
        self._ju = std.ju
        self._fmax = float(np.log(1.0 / self.pmin - 1.0))
        self._fmin = -self._fmax
        self._b0 = null.b0
        self._beta = np.zeros(p, dtype=float)
        self._q = np.full(n, null.q0, dtype=float)
        self._r = null.r.copy()
        self._v = null.v.copy()
        self._xmz = null.xmz
        self._abs_grad = np.where(std.ju, np.abs(null.grad), 0.0)
        self._strong_map = np.zeros(p, dtype=bool)
        self._active: List[int] = []
        self._active_mask = np.zeros(p, dtype=bool)
        self._xv = np.zeros(p, dtype=float)
        self._bs = np.zeros(p, dtype=float)
        self._bs0 = self._b0
        self._tolerance = compute_convergence_tolerance(self.thresh, null.dev0)
        self._dev0 = null.dev0
        self._passes = 0
        self._l1 = 0.0
        self._l2 = 0.0

        records: List[LambdaRecord] = []
        path_converged = True
        aborted = False
        for m in range(lambdas.size):
            lam = float(lambdas[m])
            prev_lam = float(lambdas[m - 1]) if m > 0 else 0.0
            self._l1 = self.alpha * lam
            self._l2 = (1.0 - self.alpha) * lam
            tlam = strong_threshold(self.alpha, lam, prev_lam)
            strong_new = update_strong_map(
                self._strong_map, self._abs_grad, vp, tlam, ~std.ju
            )
            lrec = LambdaRecord(
                lambda_index=m,
                lam=lam,
                prev_lam=prev_lam,
                alpha=self.alpha,
                tlam=tlam,
                strong_new=strong_new,
                kkt_new=[],
                strong_count=int(self._strong_map.sum()),
                sweeps=[],
                irls_cycles=0,
                b0_final=self._b0,
                converged=False,
            )
            self._current_records = lrec.sweeps
            kkt_new: List[int] = []
            cycles = 0
            done = False
            while not done:
                if self._passes >= self.max_passes:
                    raise MaxPassesError(
                        f"max_passes={self.max_passes} alcanzado en lambda m={m}"
                    )
                cycles += 1
                self._setup_wls()
                self._wls(m)
                if not self._update_irls_invariants():
                    aborted = True
                    break
                done = self._update_irls_strong_set(self._l1, kkt_new)
            lrec.irls_cycles = cycles
            lrec.kkt_new = kkt_new
            lrec.b0_final = self._b0
            lrec.beta_final = self._beta.copy()
            lrec.converged = bool(done)
            records.append(lrec)
            if not done:
                path_converged = False
                if aborted:
                    break

        # atributos publicos de inspeccion
        self.standardization_ = std
        self.weights_ = w
        self.penalty_vp_ = vp
        self.dev0_ = self._dev0
        self.tolerance_ = self._tolerance
        self.passes_ = self._passes
        self.lambda_records_ = records
        self.converged_ = bool(path_converged and not aborted)
        self.intercept_ = self._b0
        self.coef_ = self._beta.copy()
        self.gradient_ = self._abs_grad.copy()
        self.residual_ = self._r.copy()
        self.strong_map_ = self._strong_map.copy()
        self.active_ = list(self._active)
        self.n_features_in_ = p
        # FASE 36.5-B: politica de seleccion de maxnet = ULTIMO punto del
        # camino (columna nlambda / lambda minimo). Tras el bucle, self._beta
        # y self._b0 YA contienen ese ultimo modelo (warm start secuencial),
        # de modo que coef_/intercept_ quedan fijados ahi. Lo exponemos de
        # forma explicita para auditoria (NO es lambda_max ni lambda[0]).
        self.selected_lambda_index_ = int(len(records) - 1)
        self.selected_lambda_ = float(records[-1].lam) if records else None
        self._is_fitted = True
        return self

    # -- prediccion / inspeccion -------------------------------------------
    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """P(clase=1) con el esquema de estandarizacion CONGELADO del fit."""
        if not getattr(self, "_is_fitted", False):
            raise RuntimeError("GlmnetL1CD.fit debe ejecutarse primero.")
        X = np.asarray(X, dtype=float)
        std = self.standardization_
        if self.standardize:
            Xs = (X - std.xm) / std.xs
        else:
            Xs = X - std.xm
        Xs = np.where(std.ju[None, :], Xs, 0.0)
        eta = self.intercept_ + Xs @ self.coef_
        return _sigmoid_rows(eta, self._fmin, self._fmax)

    @property
    def sweep_count_(self) -> List[int]:
        """Numero de barridos por lambda (indice 0-based)."""
        return [len(rec.sweeps) for rec in self.lambda_records_]







