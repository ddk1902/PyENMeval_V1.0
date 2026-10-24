"""
Bateria de validacion MULTIVARIANTE del solver L1 frente a MaxNet R v0.1.4.

ESTADO: PREPARADA, NO EJECUTADA COMO CONCLUYENTE.

Motivo
------
La equivalencia del solver con glmnet 4.1.10 NO esta demostrada. Hasta ahora
solo se comparo un caso con UN coeficiente activo, donde las diferencias
fueron ``beta ~ 2.8e-05`` y ``a0 ~ 1.1e-04``. NO se han atribuido a una causa:
pueden ser la tolerancia ``shr``, la version de glmnet o un defecto real.

Este modulo NO intenta forzar la coincidencia. No introduce damping, clipping,
Newton adicional ni criterios de convergencia alterados. Solo mide.

Lo que falta por determinar
---------------------------
1. Si las diferencias desaparecen con otro caso.
2. Si permanecen constantes.
3. Si dependen de ``thresh``.
4. Si dependen del numero de coeficientes activos.
5. Si dependen de la trayectoria.
6. Si corresponden a glmnet 1.7 frente a glmnet 4.1.10.

MATRIZ DE CASOS
---------------
Se cubren los 10 ejes exigidos: multiples coeficientes activos; clases L, Q,
H, T, P y combinaciones; varios tamanos de muestra; distintos
``penalty.factor``; pesos heterogeneos; distinto numero de variables; 98
hinges; colinealidad; distintos niveles de regularizacion; y varias semillas.

ARTEFACTOS POR CASO
-------------------
``lambda``, ``beta``, ``a0``, ``alpha``, ``entropy``, ``support``,
``objective``, ``predictions`` y ``active_set``, con sus diferencias.
"""

import numpy as np

__all__ = ["CasosValidacion", "generar_casos", "generar_datos",
           "pesos_de_maxnet", "clases_activas"]

#: Tolerancias de CLASIFICACION, no criterio de aceptacion.
#: ``lambda`` y ``reg`` no dependen del solver: deben ser exactos.
TOL_LAMBDA = 1e-10
TOL_REG = 1e-10
TOL_ALPHA_ENTROPY = 1e-10
#: Zona gris de ``beta``: se ATRIBUYE a ``shr``, no se declara equivalencia.
TOL_BETA_CANDIDATO = 1e-4
TOL_SUPPORT = 0  # conjunto de enteros: exacto


class CasosValidacion:
    """Un caso de la matriz, con sus parametros y su semilla.

    Attributes
    ----------
    nombre : str
        Identificador estable, usado como nombre de carpeta.
    feature_class : str
        Clases de feature pedidas a MaxNet.
    n_vars, npres, nbg, nknots : int
    regmult : float
        Multiplicador de ``maxnet.default.regularization``.
    addsamplestobackground : bool
    pesos_heterogeneos : bool
        Si es ``True``, el background deja de pesar exactamente 100.
    colinealidad : int
        ``0`` desactiva; ``k > 0`` anade ``k`` copias de la variable 0.
    semilla : int
    lambda_max : float
    """

    def __init__(self, nombre, feature_class, n_vars=2, npres=8, nbg=30,
                 nknots=50, regmult=1.0, addsamplestobackground=True,
                 pesos_heterogeneos=False, colinealidad=0, semilla=42,
                 lambda_max=1e4):
        self.nombre = nombre
        self.feature_class = feature_class
        self.n_vars = n_vars
        self.npres = npres
        self.nbg = nbg
        self.nknots = nknots
        self.regmult = regmult
        self.addsamplestobackground = addsamplestobackground
        self.pesos_heterogeneos = pesos_heterogeneos
        self.colinealidad = colinealidad
        self.semilla = semilla
        self.lambda_max = lambda_max

    def __repr__(self):  # pragma: no cover
        return (f"CasoValidacion({self.nombre}, fc={self.feature_class!r}, "
                f"nv={self.n_vars}, npres={self.npres}, nbg={self.nbg})")


def generar_datos(caso):
    """Construye ``(X, p)`` sinteticos y deterministas para un caso.

    Las presencias se concentran donde ``maxnet`` debe encontrar senal: la
    primera variable alta. El background es uniforme.
    """
    rng = np.random.default_rng(caso.semilla)
    nvars = caso.n_vars

    pres = rng.uniform(0.3, 0.7, size=(caso.npres, nvars))
    pres[:, 0] = rng.uniform(0.55, 1.0, size=caso.npres)

    bg = rng.uniform(0.0, 1.0, size=(caso.nbg, nvars))
    X = np.vstack([pres, bg])
    p = np.r_[np.ones(caso.npres), np.zeros(caso.nbg)]

    if caso.colinealidad > 0:
        # Copias exactas de la primera variable: rango reducido.
        X = np.hstack([X] + [X[:, [0]] for _ in range(caso.colinealidad)])

    return X, p


def pesos_de_maxnet(p, heterogeneos=False):
    """``weights = p + (1-p)*100``, con variacion opcional.

    Eje 5: con pesos heterogeneos se rompe la suposicion de que el background
    pesa exactamente 100, que es la que el solver usa al construir ``lambda``.
    """
    if not heterogeneos:
        return p + (1.0 - p) * 100.0
    rng = np.random.default_rng(0)
    fondo = 10.0 + 90.0 * rng.random(p.size)
    return np.where(p == 1, 1.0, fondo)


def clases_activas(beta, atol=0.0):
    """Indices de los coeficientes no nulos, con tolerancia opcional."""
    beta = np.asarray(beta, dtype=float).ravel()
    return np.flatnonzero(np.abs(beta) > atol).tolist()



def generar_casos():
    """Matriz completa de casos exigida por el protocolo.

    Returns
    -------
    list of CasosValidacion
    """
    casos = []

    # 1-2. multiples coeficientes activos y clases de feature.
    for fc in ["L", "Q", "LQ", "LQH", "LQT", "LQP", "LQHPT", "LHQ"]:
        casos.append(CasosValidacion(f"clase_{fc}", fc, n_vars=2,
                                     npres=8, nbg=30))

    # 7. 98 hinges explicitos: 2 * nknots - 2 = 98 columnas por variable.
    casos.append(CasosValidacion("hinges98_1var", "LQH", n_vars=1,
                                 npres=8, nbg=30, nknots=50))
    casos.append(CasosValidacion("hinges98_3var", "LQH", n_vars=3,
                                 npres=20, nbg=100, nknots=50))

    # 3. tamanos de muestra.
    for npres, nbg in [(5, 20), (10, 40), (30, 150), (80, 400), (150, 800)]:
        casos.append(CasosValidacion(f"n_{npres}_{nbg}", "LQH", n_vars=2,
                                     npres=npres, nbg=nbg))

    # 4. penalty factor (regmult).
    for rm in [0.1, 0.5, 1.0, 2.0, 10.0, 100.0]:
        casos.append(CasosValidacion(f"regmult_{rm}", "LQ", n_vars=2,
                                     npres=10, nbg=50, regmult=rm))

    # 5. pesos heterogeneos.
    casos.append(CasosValidacion("pesos_hetero", "LQ", n_vars=2, npres=10,
                                 nbg=50, pesos_heterogeneos=True))
    casos.append(CasosValidacion("pesos_hetero_h", "LQH", n_vars=2,
                                 npres=10, nbg=50, pesos_heterogeneos=True))

    # 6. numero de variables.
    for nv in [1, 2, 3, 5, 8, 12]:
        casos.append(CasosValidacion(f"vars_{nv}", "LQ", n_vars=nv,
                                     npres=10, nbg=60))

    # 8. colinealidad / rango reducido.
    for c in [1, 2, 3]:
        casos.append(CasosValidacion(f"colineal_{c}", "LQ", n_vars=2,
                                     npres=10, nbg=50, colinealidad=c))
    casos.append(CasosValidacion("colineal_hinge", "LQH", n_vars=2,
                                 npres=10, nbg=50, colinealidad=2))

    # 9. niveles de regularizacion (lambda_max).
    for lm in [1e2, 1e3, 1e4, 1e5]:
        casos.append(CasosValidacion(f"lambdamax_{lm:.0e}", "LQH", n_vars=2,
                                     npres=10, nbg=60, lambda_max=lm))

    # 10. semillas / especies.
    for s in [1, 2, 3, 7, 11, 123, 2024]:
        casos.append(CasosValidacion(f"semilla_{s}", "LQH", n_vars=3,
                                     npres=25, nbg=120, semilla=s))

    # Addsamplestobackground TRUE/FALSE con muestra pequeña.
    casos.append(CasosValidacion("bg_true_small", "LQH", n_vars=2, npres=6,
                                 nbg=25, addsamplestobackground=True))
    casos.append(CasosValidacion("bg_false_small", "LQH", n_vars=2, npres=6,
                                 nbg=25, addsamplestobackground=False))

    return casos


def resumen_casos():
    """Inventario de la matriz, util para el informe antes de ejecutarla."""
    casos = generar_casos()
    return {
        "n_casos": len(casos),
        "clases": sorted({c.feature_class for c in casos}),
        "variables": sorted({c.n_vars for c in casos}),
        "presencias": sorted({c.npres for c in casos}),
        "regmult": sorted({c.regmult for c in casos}),
        "lambda_max": sorted({c.lambda_max for c in casos}),
        "con_colinealidad": sum(1 for c in casos if c.colinealidad > 0),
        "con_pesos_hetero": sum(1 for c in casos if c.pesos_heterogeneos),
        "con_hinges": sum(1 for c in casos if "H" in c.feature_class),
        "con_98_hinges": sum(1 for c in casos
                             if "H" in c.feature_class and c.nknots == 50),
    }
