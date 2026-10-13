# .audit_jsonl/_c18_build_report.py
# FASE 36.5-C18 step 4: build the lambda-policy specification report from
# the executed characterization tests and the referenced audit artifacts.
# Production is never modified; C1-C17 artifacts are only read.
import hashlib
import json
import subprocess
from datetime import datetime
from pathlib import Path

ROOT = Path(r"C:/Users/gomez/PyENMeval_V1.0")
O = ROOT / ".audit_jsonl"

PROD_FILES = [
    "pyenmeval/_glmnet_l1_cd.py", "pyenmeval/maxnet_model.py",
    "pyenmeval/enmevaluate.py", "pyenmeval/feature_generation.py",
    "pyenmeval/metrics.py", "pyenmeval/data_split.py",
    "pyenmeval/run_kfold.py", "pyenmeval/run_jackknife.py",
    "pyenmeval/utils.py", "pyenmeval/maxent_wrapper.py",
    "pyenmeval/__init__.py",
]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def git(*args: str) -> str:
    out = subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True,
        encoding="utf-8", errors="replace")
    return out.stdout.strip()


charact = json.loads((O / "_c18_charact.json").read_text(encoding="utf-8"))
c17 = json.loads(
    (O / "phase36_5_c17_lambda_max_penalty_factor_zero_audit.json"
     ).read_text(encoding="utf-8"))
c17c = json.loads((O / "_c17_compare.json").read_text(encoding="utf-8"))

T1 = charact["tests"]["T1_explicit_lambdas"]
T2 = charact["tests"]["T2_auto_grid"]
T2b = charact["tests"]["T2b_maxnet_grid"]
T3 = charact["tests"]["T3_early_stop"]
T4 = charact["tests"]["T4_pf_zero"]
T5 = charact["tests"]["T5_pf_inf"]
T6 = charact["tests"]["T6_intercept_standardize"]

prod_before = charact["production_sha256_before"]
prod_after = charact["production_sha256_after"]
c17_after = c17["production_sha256_after"]

report = {
    "phase": "36.5-C18",
    "title": ("Especificacion de la politica de generacion de lambdas "
              "(PyENMeval, lambdas=None)"),
    "status": "EXECUTED",
    "kind": ("INSPECTION + SPECIFICATION + CHARACTERIZATION "
             "(production NOT modified)"),
    "date_utc": datetime.utcnow().isoformat(timespec="seconds") + "Z",
    "specification_status": (
        "SPECIFIED_PENDING_CORRECTIVE_DECISION: politica recomendada "
        "documentada; implementacion pendiente de autorizacion explicita "
        "en fase correctiva con prompt independiente."),
    "global_equivalence_claim": False,
    "toolchain": {
        "python_c18": "venv 3.11.9, numpy 2.3.4, sklearn 1.7.2",
        "python_c17": c17["toolchain"]["python"]["python_version"],
        "numpy_c17": c17["toolchain"]["python"]["numpy"],
        "R": c17["toolchain"]["R"],
        "glmnet": c17["toolchain"]["glmnet"],
        "note": ("Los conteos de C18 coinciden exactamente con los de C17 "
                 "(14/8 y 3/11/8) pese al interpreter distinto."),
    },
    "production_sha256_before": prod_before,
    "production_sha256_after": prod_after,
    "production_files_modified": prod_before != prod_after,
    "git_state": {
        "head": git("rev-parse", "HEAD"),
        "head_expected_from_c17":
            "011ddf65488f0297e7ffc480c2c9417a711363b1",
        "stashes": len([x for x in git("stash", "list").splitlines() if x]),
        "note": "solo inspeccion/lectura; sin commits ni operaciones destructivas",
    },
    "referenced_artifacts_sha256": charact["referenced_artifacts_sha256"],
    "characterization_artifacts": {
        "script": ".audit_jsonl/_c18_charact.py",
        "results": ".audit_jsonl/_c18_charact.json",
        "log": ".audit_jsonl/_c18_charact.out",
    },
}

# ------------------------------------------------ current implementation state
report["current_implementation_state"] = {
    "lambdas_None": {
        "GlmnetL1CD.fit": ("lambdas es parametro POSICIAL requerido; sin "
                           "guard de tipo: None -> array([nan]) y el solver "
                           "'converge' degenerado con beta=0 (T1 probe: "
                           "n_records=1, beta_final=[0,0,0,0], sin error)"),
        "MaxNetModel.fit": ("ValueError (contrato FASE 36.5-A) salvo "
                            "maxnet_grid=True"),
        "MaxNetModel.maxnet_grid_True": (
            "rejilla maxnet 0.1.4: 10^4..10^0 * mean(reg) * sum(p)/sum(w), "
            "K=200, bit-exacta vs H_lambda.csv (T2b); INDEPENDIENTE de "
            "lambda.max; NO es la via auto de glmnet"),
        "ENMevaluate": ("inalcanzable: _train_maxent construye MaxNetModel "
                        "sin solver -> backend sklearn; 0 ocurrencias de "
                        "'lambdas'/'penalty_factor'/'maxnet_grid' en "
                        "enmevaluate.py (T static_wiring)"),
    },
    "explicit_lambdas": ("validados (no vacio, positivo, ordenado "
                         "descendente) y pasados SIN MODIFICAR (bitwise, "
                         "T1 direct_fit y maxnet_model_fit)"),
    "lambda_max": {
        "primitive": ("compute_lambda_max = max_j |g_j|/vp_j / "
                      "max(alpha,1e-3) sobre el gradiente del MODELO NULO; "
                      "mascara vp>0 y ju; usada SOLO en tests (F1)"),
        "agreement_vs_R_auto": (f"{T2['lmax_counts']} sobre las 22 "
                                "referencias reales de C17 "
                                "(identico al conteo de C17)"),
        "scope": ("14 MATCH rel<=7.3e-16 solo sin columnas libres "
                  "efectivas; 8 DIVERGENT rel 0.319..0.863 con pf=0 "
                  "efectivo (T4-A) porque glmnet recalcula el ajuste "
                  "libre antes de lambda.max"),
    },
    "geometric_grid": {
        "primitive": ("make_lambda_sequence(lmax, n, flmin): exp(log(lmax) + "
                      "arange*(log(lmax*ratio)-log(lmax))/(n-1)); SIEMPRE "
                      "n elementos; sin truncado"),
        "geometry_vs_R": ("CONFIRMED en 22/22: alf = flmin^(1/99) con K "
                          "planificada=100 (T3 all_geometry_ok=true); "
                          "identidad fix.lam exacta"),
        "classifications": T2["grid_counts"],
    },
    "early_stop": {
        "production": "NO implementado (K siempre = nlambda pedido)",
        "R_observed": (f"{T3['n_cases_K_lt_100_in_R']}/22 casos truncan "
                       "(K=44..78); H mantiene K=100"),
        "criterion": T3["early_stop_criterion"]["status"],
    },
    "penalty_factor_handling": {
        "normalization": "vp = pf*p/sum(pf) con ceros incluidos (F5/E2)",
        "pf_zero": ("vp=0 -> coordenada libre en el solver; NO hay rama "
                    "especial; el solver reproduce la columna libre de R "
                    "(T4-B diff 1.8e-16)"),
        "pf_Inf": ("normalize_penalty_factors -> vp[0]=NaN SIN error "
                   "(F11); fit con Inf -> MaxPassesError (T5); R: "
                   "Inf == exclude CONFIRMED (T5 linea R)"),
        "pf_negative": "ValueError (normalizer)",
    },
    "parameter_provenance": {
        "inherited_from_glmnet": [
            "alpha=1.0 (L1 puro)", "thresh=1e-7", "standardize=True (default)",
            "intercept=True (default)", "maxit -> max_passes=100000",
            "pmin=1e-16", "vp=pf*p/sum(pf)", "regla fuerte tlam=alpha(2*lam-prev)",
            "nlambda=100 / lambda_min_ratio (defaults R)",
        ],
        "from_maxnet": [
            "make_maxnet_lambda_grid (10^4..10^0 * mean(reg)*sum(p)/sum(w))",
            "maxnet_default_weights p+(1-p)*100",
            "penalty_factor = salida de regfun (reg*regmult)",
            "seleccion de modelo = ultima columna (C1/B2)",
        ],
        "exposed_by_MaxNetModel": ("solo lambdas/penalty_factor/maxnet_grid; "
                                   "thresh/standardize/intercept/pmin NO "
                                   "expuestos (hay que pasar backend "
                                   "explicito)"),
        "note": ("Reproducir glmnet en detalle NO implica reproducir "
                 "maxnet ni ENMeval: maxnet usa rejilla fija y ultima "
                 "columna; ENMeval-r queda fuera del alcance de la "
                 "evidencia de C17/C18."),
    },
}

report["static_wiring"] = charact["static_wiring"]

# ---------------------------------------------------------------- decision table
# Columnas: contrato de la API PyENMeval (actual) | glmnet observado (R) |
# maxnet observado | politica propuesta para PyENMeval | clasificacion.
DT = []


def row(n, **kw):
    kw["scenario"] = n
    DT.append(kw)


row("1_all_predictors_penalized",
    api_contract=("solver='glmnet' exige lambdas explicitos; ninguna via "
                  "auto glmnet cableada (F1)"),
    glmnet_observed=("lambda.max = modelo nulo max|g|/vp con "
                     "vp=pf*p/sum(pf); CONFIRMED 14 casos rel<=7.3e-16 "
                     "incl. no-uniformes D/Dpos (T2)"),
    maxnet_observed=("sin lambda.max: rejilla fija 10^4..10^0 * scale, "
                     "K=200 (T2b bit-exacta)"),
    proposed_policy=("si alguna vez se implementa auto-glmnet, usar "
                     "compute_lambda_max tal cual para esta clase "
                     "(evidencia lo respalda)"),
    classification="CONFIRMED",
    evidence="T2 per_case (H/A,D,Dpos; C15/A,D,Dpos; SYN/*); C17 F2/F5")

row("2_single_pf_zero",
    api_contract=("penalty_factor aceptado como vector 'reg' crudo; pf=0 "
                  "no documentado como caso nulo"),
    glmnet_observed=("lambda.max se calcula DESPUES del ajuste libre "
                     "convergido a thresh: modelo nulo RECHAZADO "
                     "(rel 0.583 H/B, 0.710 C15/B); valor exacto a "
                     "thresh=1e-7 NOT_DETERMINED (C17 F3)"),
    maxnet_observed="maxnet delega en glmnet (no tiene logica propia de lambda.max)",
    proposed_policy=("NO auto-generar; si se autoriza, arranque "
                     "libre-primero con CD acotado a thresh; jamas "
                     "declarar equivalencia sin prueba discriminante"),
    classification="PARTIALLY_CONFIRMED",
    evidence="T4-A (rel_range[0]=0.319), C17 F3/F4, variante t12")

row("3_multiple_pf_zero",
    api_contract="igual que fila 2 (vector completo)",
    glmnet_observed=("igual mecanismo con 2 columnas libres: rel 0.863 "
                     "H/C (el mayor); trayectoria H/C divergente ya en "
                     "m=0 (C17 F9)"),
    maxnet_observed="idem fila 2",
    proposed_policy=("igual que fila 2; exige prueba con free-first antes "
                     "de implementar"),
    classification="PARTIALLY_CONFIRMED",
    evidence="T4-A (rel_range[1]=0.863), C17 F9 H/C")

row("4_positive_nonuniform_pf",
    api_contract="penalty_factor crudo -> backend lo normaliza vp=pf*p/sum(pf)",
    glmnet_observed=("vp con ceros INCLUIDOS en la suma: E2 discrimina "
                     "4/3 exacto; dropfree 3/4; Dpos rel 0 (T2 MATCH, "
                     "C17 F5); trayectorias usuario no-uniformes MATCH "
                     "(C16 10 caminos exactos)"),
    maxnet_observed="regfun*regmult entra CRUDO en la escala mean(reg)",
    proposed_policy="mantener normalize_penalty_factors (validado); OK para auto-lambda",
    classification="CONFIRMED",
    evidence="T2 D/Dpos/Epos, C17 discriminators E2/dropfree, C16 F2")

row("5_penalty_factor_inf",
    api_contract=("NO soportado ni documentado; hoy produce NaN silencioso "
                  "(defecto F11)"),
    glmnet_observed=("Inf == exclude: lambda_identical=TRUE y "
                     "beta_identical=TRUE (linea R real en T5)"),
    maxnet_observed="regfun emite valores finitos positivos; Inf nunca aparece",
    proposed_policy=("NOT_SUPPORTED: rechazar Inf/NaN explicitamente con "
                     "ValueError en normalize_penalty_factors (fase "
                     "correctiva); pf=0 o exclude explicito son las rutas "
                     "validas de exclusion"),
    classification="NOT_SUPPORTED",
    evidence="T5 (vp nan, MaxPassesError m=5, linea R inf_vs_exclude), C17 F7/F11")

row("6_lambdas_none",
    api_contract=("MaxNetModel: ValueError (contrato 36.5-A) salvo "
                  "maxnet_grid=True (opt-in maxnet, no glmnet); "
                  "GlmnetL1CD.fit(None): SIN guard -> ajuste degenerado "
                  "silencioso beta=0 (T1)"),
    glmnet_observed=("via auto completa: lambda.max + rejilla geometrica + "
                     "early-stop; parcialmente caracterizada (14/22 "
                     "lambda.max, geometria 22/22) y parcialmente "
                     "NOT_DETERMINED (lambda.max pf=0, criterio early-stop)"),
    maxnet_observed="rejilla fija 200 bit-exacta (T2b); NO depende de lambda.max",
    proposed_policy=("MANTENER el rechazo explicito (ValueError) como "
                     "politica P1; NO habilitar auto-glmnet hasta fase "
                     "correctiva con (a) free-first, (b) early-stop, "
                     "(c) frontera m=0; anadir guard de tipo en "
                     "GlmnetL1CD.fit (P4)"),
    classification="CONFIRMED (comportamiento actual); auto-glmnet NOT_SUPPORTED todavia",
    evidence="T1 validation, T2, T3, static_wiring, C17 F1/F8")

row("7_explicit_lambda_sequence",
    api_contract="lambdas requerido; no vacio, positivo, ordenado descendente",
    glmnet_observed="secuencia de usuario usada verbatim (runs huge K=1 y t12)",
    maxnet_observed="pasa su rejilla de 200 como secuencia explicita",
    proposed_policy="MANTENER: la secuencia explicita NUNCA se modifica (T1 bitwise)",
    classification="CONFIRMED",
    evidence="T1 direct_fit/maxnet_model_fit bitwise=True")

row("8_grid_with_early_stop",
    api_contract=("no existe truncado en produccion: make_lambda_sequence "
                  "devuelve siempre nlambda"),
    glmnet_observed=("geometria EXACTA lambda_m=lambda.max*flmin^(m/99) con "
                     "alf sobre K planificada=100 aunque trunque (15/22 con "
                     "K<100); criterio de corte (dev/fdev) NOT_DETERMINED"),
    maxnet_observed="sin early-stop: K=200 fija por formula",
    proposed_policy=("geometria CONFIRMED -> reutilizable; early-stop SOLO "
                     "tras determinar el criterio (bloqueado: falta dump R "
                     "de dev por lambda); alternativa documentable: K=100 "
                     "completa como semantica propia PyENMeval"),
    classification="PARTIALLY_CONFIRMED (geometria) / NOT_DETERMINED (criterio)",
    evidence="T3 all_geometry_ok=true, K<100=15, blocked_on")

row("9_intercept_true_false",
    api_contract="intercept param del backend; no expuesto por MaxNetModel",
    glmnet_observed=("con rejilla explicita: 4 combos MATCH a 1e-9 vs dumps "
                     "R reales (T6) y C13 intercept=False MATCH 6.7e-15; "
                     "con via AUTO no hay referencia R -> NOT_DETERMINED"),
    maxnet_observed="maxnet siempre con intercept (default glmnet)",
    proposed_policy=("politica de lambdas NO cambia con intercept hasta "
                     "que exista run R auto intercept=FALSE; documentar "
                     "ambito standardize=FALSE/intercept=TRUE de C17"),
    classification="PARTIALLY_CONFIRMED",
    evidence="T6 matrix_results, T6.auto_lambda_max_dependence, C13/C14")

row("10_standardize_true_false",
    api_contract=("standardize param del backend; no expuesto por "
                  "MaxNetModel (default True en GlmnetL1CD)"),
    glmnet_observed=("con rejilla explicita: 4 combos MATCH a 1e-9 (T6, "
                     "tolerancia 1e-9 heredada de C14); con via AUTO solo "
                     "standardize=FALSE -> standardize=TRUE "
                     "NOT_DETERMINED (py lambda.max 0.001718 vs 0.0006475)"),
    maxnet_observed="maxnet corre con standardize=TRUE por defecto en R",
    proposed_policy=("ambito de C17 explicito: standardize=FALSE; NO "
                     "extrapolar lambda.max a standardize=TRUE sin run R "
                     "auto nuevo"),
    classification="PARTIALLY_CONFIRMED",
    evidence="T6 matrix_results, T6.auto_lambda_max_dependence")

report["decision_table"] = DT

# ------------------------------------------------------------ evidence by scenario
report["evidence_by_scenario"] = {
    "1_all_predictors_penalized": {
        "test": "T2",
        "lambda_max_counts": T2["lmax_counts"],
        "grid_counts": T2["grid_counts"],
        "consistent_with_c17": T2["consistent_with_c17_recorded"],
        "reference_integrity": T2["reference_integrity"],
        "per_case_head": {
            k: {"rel_lmax": v["rel_lmax"], "cls": v["lmax_classification"],
                "grid": v["grid_classification"]}
            for k, v in list(T2["per_case"].items())
            if k.split("/")[1] in ("A", "D", "Dpos")},
    },
    "2_and_3_pf_zero": {
        "test": "T4",
        "A_rel_range": T4["A_lambda_max_layer"]["rel_range"],
        "A_all_divergent": T4["A_lambda_max_layer"]["all_divergent"],
        "A_cases": T4["A_lambda_max_layer"]["cases"],
        "B_solver": T4["B_solver_layer"],
    },
    "4_nonuniform_positive": {
        "test": "T2 (D/Dpos/Epos) + C16 previo",
        "note": ("todos los casos D/Dpos/Epos con lambda.max MATCH y "
                 "trayectorias sobre rejilla R clasificadas en C17"),
    },
    "5_pf_inf": {
        "test": "T5",
        "normalize": T5["production_behavior"],
        "fit": T5["fit_with_pf_Inf"],
        "R_reference_lines": T5["R_reference"]["lines"],
        "C17_F7": T5["R_reference"]["C17_F7"]["status"],
    },
    "6_lambdas_none": {
        "test": "T1 + static_wiring",
        "validation": T1["validation"],
        "static_wiring": charact["static_wiring"],
    },
    "7_explicit_sequence": {
        "test": "T1",
        "direct_fit": T1["direct_fit"],
        "maxnet_model_fit": T1["maxnet_model_fit"],
    },
    "8_early_stop": {
        "test": "T3",
        "all_geometry_ok": T3["all_geometry_ok"],
        "n_cases_K_lt_100": T3["n_cases_K_lt_100_in_R"],
        "criterion": T3["early_stop_criterion"],
    },
    "9_intercept": {
        "test": "T6",
        "matrix": {k: {"d_beta": v["d_beta_path"], "d_eta": v["d_eta_path"],
                       "beta_match_1e9": v["beta_match_1e9"],
                       "passes_match": v["passes_match"]}
                   for k, v in T6["matrix_results"].items()},
        "auto_lambda_max": T6["auto_lambda_max_dependence"],
    },
    "10_standardize": {
        "test": "T6",
        "note": ("misma matriz 2x2; la via AUTO solo tiene evidencia con "
                 "standardize=FALSE (ambito C17)"),
    },
    "maxnet_optin_grid": {
        "test": "T2b",
        "bit_exact_vs_H_lambda": T2b["bit_exact"],
        "max_rel_diff": T2b["max_rel_diff"],
    },
}

# ------------------------------------------------------- pending discrepancies
report["pending_discrepancies"] = [
    {"id": "D1",
     "issue": ("lambda.max divergente en los 8 casos pf=0-efectivos "
               "(rel 0.319..0.863) entre compute_lambda_max (modelo nulo) "
               "y R glmnet (post ajuste libre)"),
     "status": "OPEN — mecanismo CONFIRMED, valor exacto NOT_DETERMINED "
               "para thresh=1e-7",
     "blocking": False,
     "resolution_path": ("fase correctiva: arranque libre-primero con CD "
                         "acotado a thresh; regresion vs 22 rejillas R")},
    {"id": "D2",
     "issue": ("early-stop ausente: 15/22 rejillas R truncan K<100; "
               "produccion siempre nlambda"),
     "status": "OPEN — geometria CONFIRMED, criterio NOT_DETERMINED",
     "blocking": True,
     "resolution_path": ("bloqueado hasta dump R de dev explicada por "
                         "lambda (o decide semantica K=100 propia)")},
    {"id": "D3",
     "issue": ("4 trayectorias divergentes (H/C, C15/A, C15/E, C15/Epos) "
               "con PRIMERA divergencia en m=0 (frontera lambda.max)"),
     "status": "OPEN (C17 F9)",
     "blocking": False,
     "resolution_path": ("manejo explicito de frontera: modelo exactamente "
                         "nulo/libre en m=0 antes del warm-start")},
    {"id": "D4",
     "issue": ("pf=Inf: vp NaN silencioso en normalize_penalty_factors; "
               "fit acaba en MaxPassesError (T5 m=5)"),
     "status": "DEFECT IN PRODUCTION (C17 F11) — sin fix en C18",
     "blocking": False,
     "resolution_path": "validar Inf/NaN y rechazar con ValueError"},
    {"id": "D5",
     "issue": ("GlmnetL1CD.fit(None) sin guard de tipo: ajuste degenerado "
               "silencioso con beta=0 y converged=True (T1)"),
     "status": "NEW IN C18 — production sin modificar",
     "blocking": False,
     "resolution_path": "guard explicito: lambdas None -> ValueError"},
    {"id": "D6",
     "issue": ("MaxNetModel no expone thresh/standardize/intercept/pmin "
               "(GlmnetL1CD() defaults: standardize=True)"),
     "status": "API GAP (documentado en T1)",
     "blocking": False,
     "resolution_path": "exponer knobs o documentar backend explicito"},
    {"id": "D7",
     "issue": ("ENMevaluate sin ruta a solver='glmnet' ni politica de "
               "lambdas (0 ocurrencias en enmevaluate.py)"),
     "status": "SCOPE GAP (documentado)",
     "blocking": False,
     "resolution_path": "decision de producto en fase de integracion"},
    {"id": "D8",
     "issue": ("descripciones D/E desactualizadas en _c17_fixtures.json "
               "(recomendacion C17 (d), pendiente)"),
     "status": "OPEN — artefacto C17 no modificado en C18",
     "blocking": False,
     "resolution_path": "correccion documental en fase correctiva"},
    {"id": "D9",
     "issue": ("lambda.max automatico NOT_DETERMINED bajo "
               "standardize=TRUE / intercept=FALSE (sin run R auto)"),
     "status": "BLOCKED",
     "blocking": True,
     "resolution_path": ("run R auto con esos flags si la politica lo "
                         "necesita; si no, acotar contrato")},
]

# --------------------------------------------- characterization tests executed
report["characterization_tests"] = {
    "executed": [
        {"id": "T1", "objective": ("secuencia explicita no se modifica + "
                                   "validaciones de contrato"),
         "references": ["_c17_R_SYN_A_auto_lambda.csv (R real)"],
         "result": "PASS (bitwise=True; ValueErrors activos; None sin guard)",
         "artifact": "_c18_charact.json#T1_explicit_lambdas"},
        {"id": "T2", "objective": ("extremos/numero de la rejilla automatica "
                                   "y acuerdo con las 22 rejillas R"),
         "references": ["22 _c17_R_*_auto_lambda.csv (sha256 verificados "
                        "contra los registrados en C17)"],
         "result": (f"PASS: {T2['lmax_counts']} lmax; {T2['grid_counts']}; "
                    "consistente con C17"),
         "artifact": "_c18_charact.json#T2_auto_grid"},
        {"id": "T2b", "objective": "rejilla maxnet opt-in vs referencia real",
         "references": ["tests/fixtures/phase36_4/H_lambda.csv"],
         "result": "PASS: bit_exact=True, max_rel_diff=0.0",
         "artifact": "_c18_charact.json#T2b_maxnet_grid"},
        {"id": "T3", "objective": ("criterio de parada temprana vs "
                                   "referencias disponibles"),
         "references": ["22 _c17_R_*_auto_lambda.csv"],
         "result": ("PASS geometria 22/22; GAP estructural 15/22; "
                    "criterio NOT_DETERMINED (bloqueado)"),
         "artifact": "_c18_charact.json#T3_early_stop"},
        {"id": "T4", "objective": ("casos pf=0 no se tratan automaticamente "
                                   "como modelo nulo"),
         "references": ["8 _c17_R_*_auto_lambda/beta.csv"],
         "result": ("PASS: capa lambda.max DIVERGE (rel 0.319..0.863) "
                    "=> no equivalente; capa solver libre reproducida "
                    "(diff 1.8e-16)"),
         "artifact": "_c18_charact.json#T4_pf_zero"},
        {"id": "T5", "objective": "pf=Inf coherente con el contrato elegido",
         "references": ["_c17_r_auto.out (linea inf_vs_exclude, R real)"],
         "result": ("DEFECT: NaN silencioso en normalize; fit->"
                    "MaxPassesError; R Inf==exclude TRUE/TRUE"),
         "artifact": "_c18_charact.json#T5_pf_inf"},
        {"id": "T6", "objective": ("intercept/standardize no introducen "
                                   "diferencias no documentadas"),
         "references": ["_c14_R_{A_TT,B_TF,C_FT,D_FF}_{beta,a0,eta}.csv"],
         "result": (f"PASS rejilla explicita: beta_match="
                    f"{T6['all_beta_match']}, eta_match="
                    f"{T6['all_eta_match']} (tol 1e-9 C14); auto-lambda "
                    "NOT_DETERMINED"),
         "artifact": "_c18_charact.json#T6_intercept_standardize"},
    ],
    "proposed_not_executed": [
        {"id": "T7", "objective": ("lambda.max auto con standardize=TRUE e "
                                   "intercept=FALSE vs R"),
         "blocked_on": "run R auto con esos flags (no existe; requiere "
                       "ejecucion R nueva en fase autorizada)"},
        {"id": "T8", "objective": ("criterio de early-stop de R (dev/fdev) "
                                   "reproducido"),
         "blocked_on": "dump R de dev explicada por lambda del run auto"},
        {"id": "T9", "objective": ("free-first lambda.max: CD acotado a "
                                   "thresh reproduciendo el valor R"),
         "blocked_on": "implementacion candidata (fase correctiva) + regresion"},
    ],
}

# ------------------------------------------------------------ compatibility risks
report["compatibility_risks"] = [
    {"risk": ("habilitar auto-glmnet con lambdas=None romperia el contrato "
              "36.5-A/36.5-B (ValueError explicito) y sus regresiones"),
     "severity": "ALTA", "mitigation": "mantener rechazo hasta fase correctiva"},
    {"risk": ("anadir early-stop cambiaria K de las rejillas -> rompe "
              "tests que asumen K=nlambda"),
     "severity": "MEDIA", "mitigation": "flag opt-in y regresion vs 22 R"},
    {"risk": ("validar pf=Inf con ValueError podria romper llamadas que "
              "hoy fallan despues (MaxPassesError) - comportamiento "
              "observable distinto"),
     "severity": "BAJA", "mitigation": "el comportamiento actual ya es "
     "fracaso; el error temprano es compatible"},
    {"risk": ("guard para lambdas=None en GlmnetL1CD.fit: bajo - el "
              "comportamiento actual (beta=0 silencioso) es un fallo, no "
              "una feature"),
     "severity": "BAJA", "mitigation": "test de regresion nuevo"},
    {"risk": "cambiar valores de tolerancia para forzar coincidencias",
     "severity": "PROHIBIDO", "mitigation": "restriccion de fase mantenida"},
    {"risk": ("exponer knobs thresh/standardize/intercept en MaxNetModel "
              "cambia la firma publica"),
     "severity": "MEDIA", "mitigation": "parametros keyword-only opcionales"},
]

# ------------------------------------------------------------- recommended policy
report["recommended_policy"] = {
    "P1_lambdas_None_solver_glmnet": (
        "RECHAZO EXPLICITO (ValueError) - mantener el contrato 36.5-A. "
        "NO habilitar auto-generacion glmnet-style hasta que (a) free-first "
        "CD acotado a thresh este implementado y validado, (b) el "
        "early-stop este implementado o la semantica K=100 propia este "
        "documentada, (c) la frontera m=0 este manejada. "
        "Clasificacion actual: comportamiento CONFIRMED, auto-glmnet "
        "NOT_SUPPORTED."),
    "P2_maxnet_grid_optin": (
        "MANTENER maxnet_grid=True como UNICA via auto, documentada como "
        "semantica maxnet 0.1.4 (bit-exacta vs H_lambda.csv, T2b), "
        "explicitamente NO equivalente a lambda.max de glmnet ni a "
        "ENMeval-r."),
    "P3_pf_Inf": (
        "NOT_SUPPORTED: validar pf finito en normalize_penalty_factors y "
        "rechazar Inf/NaN con ValueError (D4). La exclusion canonica "
        "validada es pf=0; si se quiere 'exclude', sera una feature "
        "explicita con regresion vs los runs inf_vs_exclude de R."),
    "P4_type_guard": (
        "GlmnetL1CD.fit debe rechazar lambdas=None con ValueError "
        "(guard de tipo) - hoy produce un ajuste degenerado silencioso "
        "(D5, T1)."),
    "P5_scope_of_equivalence": (
        "Cualquier afirmacion de equivalencia futura debe ser POR CLASE de "
        "escenario (tabla de decision) con bandas pre-registradas; queda "
        "PROHIBIDO declarar equivalencia global. lambda.max con pf=0 a "
        "thresh=1e-7 permanece NOT_DETERMINED hasta prueba discriminante "
        "(T9 bloqueado)."),
    "decision_on_ambit": (
        "Las conclusiones de lambda.max de C17/C18 son validas SOLO con "
        "standardize=FALSE, intercept=TRUE, alpha=1, thresh=1e-7, "
        "pmin=1e-16, R glmnet 4.1.10; no extrapolables (D9)."),
}

report["last_demonstrable_divergence_point"] = {
    "point": "lambda.m en m=0 (la frontera lambda.max) de la rejilla auto",
    "proof": [
        ("capa lambda.max: en los 8 casos pf=0-efectivos la DIVERGENCIA "
         "comienza exactamente en el elemento 0 de la rejilla (T2 "
         "prefix_first_divergence_m=0; rel 0.319..0.863 en T4-A)"),
        ("capa trayectoria (sobre la rejilla R exacta): las 4 "
         "divergencias de C17 tienen la primera divergencia en m=0 "
         "(C17 F9: H/C, C15/A, C15/E, C15/Epos)"),
        ("en los 18 casos restantes, el prefijo/la rejilla completa "
         "coinciden rel<=1e-12 (14 lambda.max MATCH, 11 con "
         "PREFIX_MATCH y 3 MATCH_TOTAL); aguas abajo la trayectoria "
         "reproduce las referencias dentro de las bandas de C17"),
    ],
    "implication": ("la politica auto-glmnet esta bloqueada fundamentalmente "
                    "en la PRIMERA lambda: calcular lambda.max con ajuste "
                    "libre y arrancar el camino exactamente en la frontera; "
                    "aguas abajo la implementacion esta sustancialmente "
                    "alineada"),
}

# ------------------------------------------------------------------- limitations
report["limitations"] = [
    "Sin declaracion de equivalencia global (global_equivalence_claim=false).",
    ("C18 no ejecuto R: reutiliza referencias reales de C17/C14; no hay "
     "runs nuevos (T7/T8/T9 bloqueados)."),
    ("Ambito C17: standardize=FALSE, intercept=TRUE, H/C15/SYN p<=196; "
     "el valor exacto de lambda.max con pf=0 a thresh=1e-7 sigue "
     "NOT_DETERMINED."),
    ("El free-fit candidato (IRLS-Newton) difiere del CD interno de glmnet "
     "(C17: rel 3.5e-6..5e-5); no se ensayo en C18 (T9)."),
    "El criterio de early-stop no esta reverse-engineered; solo la "
    "geometria y los K observados.",
    ("ENMevaluate no tiene ruta al backend glmnet: la politica solo aplica "
     "a usos directos de MaxNetModel/GlmnetL1CD hoy (D7)."),
    ("Runner C18 = venv 3.11.9 (C17 = Inkscape 3.12.9); la coincidencia "
     "exacta de conteos entre ambos runners reduce pero no elimina el "
     "riesgo de plataforma."),
    ("No se modifico produccion ni ningun artefacto C1-C17; la "
     "documentacion desactualizada de _c17_fixtures.json sigue pendiente "
     "(D8)."),
]

# ------------------------------------------------- corrective phase decision
report["corrective_phase_decision"] = {
    "authorized": True,
    "conditions": [
        "prompt independiente con hipotesis concreta (no esta fase)",
        "sin cambios de tolerancias; bandas pre-registradas",
        ("regresion obligatoria: tests existentes + 22 rejillas R de C17 + "
         "matriz C14"),
        "production solo en la fase correctiva autorizada; C1-C17 intactos",
    ],
    "candidate_hypothesis_H18": (
        "Un arranque libre-primero (ajustar columnas pf=0 sin penalizar "
        "con CD acotado a thresh y calcular lambda.max con esos gradientes) "
        "reduce la divergencia de lambda.max en los 8 casos pf=0-efectivos "
        "por debajo de la banda NRD (rel<=1e-6) respecto al valor R auto "
        "observado; si queda en NRD (no bitwise), se documenta como "
        "diferencia de representacion con evidencia, sin declarar "
        "equivalencia."),
    "scope_from_c17_next_step": [
        ("(a) politica lambdas=None: free-first con CD acotado a thresh, o "
         "rechazo explicito (P1 lo mantiene mientras tanto)"),
        ("(b) anadir early-stop SOLO tras resolver D2 (dump de dev R) o "
         "documentar K=100 propio"),
        "(c) forzar modelo nulo/libre exacto en m=0 (frontera)",
        "(d) corregir docs D/E de _c17_fixtures.json (D8)",
        "(e) validar o rechazar pf=Inf en normalize_penalty_factors (D4/P3)",
        "(nuevo, C18) guard de tipo lambdas=None en GlmnetL1CD.fit (D5/P4)",
    ],
    "explicitly_not_authorized_here": (
        "Ninguna modificacion de produccion en C18; no se creo ninguna "
        "implementacion de lambda.max por aproximacion observada."),
}

report["next_step"] = (
    "Leer el prompt de la fase correctiva 36.5-C19 (o la que corresponda) "
    "si existe; si no, esperar instrucciones. Toda fase correctiva debe "
    "partir de la hipotesis H18 y las pruebas de regresion listadas en "
    "corrective_phase_decision.")

# ------------------------------------------------------------------ validation
prod_now = {f: sha256(ROOT / f) for f in PROD_FILES}
report["validation"] = {
    "production_hashes_unchanged_during_build":
        prod_now == prod_after,
    "production_hashes_match_c17_after":
        all(prod_now[k].upper() == v.upper() for k, v in c17_after.items()),
    "decision_table_rows": len(DT),
    "n_discrepancies": len(report["pending_discrepancies"]),
    "n_tests_executed": len(report["characterization_tests"]["executed"]),
    "charact_tests_with_errors": charact["n_tests_with_errors"],
    "c17_counts_reproduced":
        T2["lmax_counts"] == {"MATCH": 14, "DIVERGENT": 8}
        and T2["grid_counts"] == {"MATCH_TOTAL": 3,
                                  "PREFIX_MATCH_R_EARLY_STOP": 11,
                                  "DIVERGENT_AT_LAMBDA_MAX": 8}
        and T2["consistent_with_c17_recorded"] is True,
    "global_equivalence_claim": False,
}

out = O / "phase36_5_c18_lambda_policy_spec.json"
# roundtrip check over the report body BEFORE embedding the flag itself
report["validation"]["json_roundtrip_ok"] = (
    json.loads(json.dumps(report, default=str)) == report)
text = json.dumps(report, indent=1, default=str, ensure_ascii=False)
out.write_text(text, encoding="utf-8")
back = json.loads(out.read_text(encoding="utf-8"))
print("WROTE", out, len(text.encode("utf-8")), "bytes")
print("json roundtrip:", back["validation"]["json_roundtrip_ok"])
print("decision rows:", back["validation"]["decision_table_rows"],
      "tests:", back["validation"]["n_tests_executed"],
      "c17 reproduced:", back["validation"]["c17_counts_reproduced"])
print("prod unchanged:", not back["production_files_modified"],
      "| hashes match C17:", back["validation"]["production_hashes_match_c17_after"],
      "| during build:", back["validation"]["production_hashes_unchanged_during_build"])







