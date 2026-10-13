# .audit_jsonl/_c18_charact.py
# FASE 36.5-C18 step 3: characterization tests (non-destructive).
#
# Production pyenmeval is imported READ-ONLY and never modified. References
# are the REAL R glmnet 4.1.10 dumps produced in C17 (auto grids, beta, a0)
# and in C14 (intercept x standardize matrix). No synthetic Python reference
# is ever used to validate the Python implementation.
#
# Tests:
#   T1  explicit lambda sequences are passed through unmodified (+validation)
#   T2  automatic grid: extremes, count, and agreement with the R references
#   T2b maxnet opt-in grid vs the real H_lambda.csv reference
#   T3  early-stop: R truncation geometry vs production (structural gap)
#   T4  pf=0 cases: lambda.max layer + solver layer (not silently null-model)
#   T5  pf=Inf: current production behavior vs R exclude-equivalence
#   T6  intercept/standardize matrix vs real C14 R dumps (+ auto-lambda gaps)
#
# Writes .audit_jsonl/_c18_charact.json
import hashlib
import json
import sys
import traceback
from pathlib import Path

import numpy as np

ROOT = Path(r"C:/Users/gomez/PyENMeval_V1.0")
sys.path.insert(0, str(ROOT))
from pyenmeval import _glmnet_l1_cd as M          # noqa: E402
from pyenmeval.maxnet_model import MaxNetModel    # noqa: E402

O = ROOT / ".audit_jsonl"
F = ROOT / "tests" / "fixtures" / "phase36_4"

PROD_FILES = [
    "pyenmeval/_glmnet_l1_cd.py", "pyenmeval/maxnet_model.py",
    "pyenmeval/enmevaluate.py", "pyenmeval/feature_generation.py",
    "pyenmeval/metrics.py", "pyenmeval/data_split.py",
    "pyenmeval/run_kfold.py", "pyenmeval/run_jackknife.py",
    "pyenmeval/utils.py", "pyenmeval/maxent_wrapper.py",
    "pyenmeval/__init__.py",
]

REL_MATCH = 1e-12
REL_NRD = 1e-6
AUDIT_TOL = 1e-9  # precedente C14 (no se cambia en C18)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def load(path: Path, ndmin=2):
    return np.loadtxt(path, delimiter=",", ndmin=ndmin)


def load_vec(path: Path):
    return np.atleast_1d(np.loadtxt(path, delimiter=","))


def lmax_class(rel):
    if rel <= REL_MATCH:
        return "MATCH"
    if rel <= REL_NRD:
        return "NUMERICAL_REPRESENTATION_DIFFERENCE"
    return "DIVERGENT"


report = {
    "phase": "36.5-C18",
    "step": "3-characterization",
    "production_sha256_before": {f: sha256(ROOT / f) for f in PROD_FILES},
    "tests": {},
    "errors": [],
}


def T(tid, desc):
    print(f"--- {tid}: {desc}", flush=True)
    return {"id": tid, "description": desc}


# ===================================================================== T1
t1 = T("T1", "explicit lambda sequences pass through unmodified")
try:
    X = load(O / "_c17_SYN_X.csv")
    y = load_vec(O / "_c17_SYN_y.csv")
    w = load_vec(O / "_c17_SYN_w.csv")
    lam_ref = load_vec(O / "_c17_R_SYN_A_auto_lambda.csv")  # real R sequence

    sol = M.GlmnetL1CD(alpha=1.0, thresh=1e-7, standardize=False,
                       intercept=True, max_passes=100000, pmin=1e-16)
    sol.fit(X, y, lam_ref, sample_weight=w)
    rec = np.array([r.lam for r in sol.lambda_records_])
    t1["direct_fit"] = {
        "n_in": int(lam_ref.size),
        "n_records": int(rec.size),
        "bitwise_equal": bool(np.array_equal(rec, lam_ref)),
        "all_converged": bool(all(r.converged for r in sol.lambda_records_)),
    }

    mm = MaxNetModel(solver="glmnet")
    mm.fit(X, y, lambdas=lam_ref, sample_weight=w)
    rec2 = np.array([r.lam for r in mm.backend_.lambda_records_])
    t1["maxnet_model_fit"] = {
        "n_in": int(lam_ref.size),
        "n_records": int(rec2.size),
        "bitwise_equal": bool(np.array_equal(rec2, lam_ref)),
        "note": ("MaxNetModel(solver='glmnet') construye GlmnetL1CD() con "
                 "defaults (standardize=True); los knobs thresh/standardize/"
                 "intercept/pmin no son expuestos por MaxNetModel.fit."),
    }

    def probe(fn):
        try:
            fn()
            return {"raised": None}
        except Exception as exc:  # noqa: BLE001
            return {"raised": repr(exc)}

    def probe_none_direct():
        try:
            s2 = M.GlmnetL1CD(max_passes=20)
            with np.errstate(invalid="ignore"):
                s2.fit(X, y, None, sample_weight=w)
            B = np.vstack([r.beta_final for r in s2.lambda_records_])
            return {"raised": None,
                    "n_records": int(len(s2.lambda_records_)),
                    "nan_in_beta": int(np.isnan(B).sum()),
                    "beta_final": [float(v) for v in B[-1]],
                    "all_converged": bool(all(r.converged
                                              for r in s2.lambda_records_)),
                    "observation": ("sin guard de tipo: None -> "
                                    "array([nan]); el umbral fuerte y las "
                                    "comparaciones con nan dejan conjuntos "
                                    "vacios y el solver 'converge' "
                                    "degenerado SIN error ni coeficientes")}
        except Exception as exc:  # noqa: BLE001
            return {"raised": repr(exc)}

    t1["validation"] = {
        "empty": probe(lambda: sol.fit(X, y, np.array([]))),
        "ascending": probe(lambda: sol.fit(X, y, lam_ref[::-1].copy())),
        "nonpositive": probe(lambda: sol.fit(
            X, y, np.array([1.0, -0.5, 0.1]))),
        "None_guarded_at_MaxNetModel": probe(lambda: MaxNetModel(
            solver="glmnet").fit(X, y, lambdas=None, maxnet_grid=False)),
        "None_direct_to_GlmnetL1CD": probe_none_direct(),
    }
    t1["verdict"] = ("CONFIRMED: secuencia explicita sin modificar "
                     "(bitwise) y validaciones de contrato activas; "
                     "None directo al solver NO tiene guard de tipo "
                     "(ver None_direct_to_GlmnetL1CD).")
except Exception:
    t1["error"] = traceback.format_exc()
report["tests"]["T1_explicit_lambdas"] = t1
print(json.dumps(t1, default=str)[:900], flush=True)


# ===================================================================== T2
t2 = T("T2", "automatic grid: extremes, count, agreement with real R grids")
try:
    c17c = json.loads((O / "_c17_compare.json").read_text(encoding="utf-8"))
    ds_defs = {
        "H": (F / "H_mm.csv", F / "H_p.csv", F / "H_w.csv",
              ("A", "B", "C", "D", "E", "Dpos", "Epos")),
        "C15": (O / "_c15_X.csv", O / "_c15_y.csv", O / "_c15_w.csv",
                ("A", "B", "C", "D", "E", "Dpos", "Epos")),
        "SYN": (O / "_c17_SYN_X.csv", O / "_c17_SYN_y.csv",
                O / "_c17_SYN_w.csv",
                ("A", "B", "C", "D", "E", "E2", "Dpos", "Epos")),
    }
    counts_lmax = {}
    counts_grid = {}
    integrity_bad = []
    per_case = {}
    for ds, (px, py_, pw, tags) in ds_defs.items():
        Xd = load(px)
        yd = load_vec(py_)
        wd = load_vec(pw)
        n, p = Xd.shape
        flmin = 0.01 if n < p else 1e-4
        wn = wd / wd.sum()
        std = M.weighted_standardize(Xd, wn, intr=True, isd=False)
        null = M.compute_null_state(std.Xs, yd, wn, has_intercept=True)
        for tag in tags:
            pf = load_vec(O / f"_c17_{ds}_pf_{tag}.csv")
            lam_R = load_vec(O / f"_c17_R_{ds}_{tag}_auto_lambda.csv")
            rec_sha = c17c["datasets"][ds]["cases"][tag]["R_reference"][
                "lambda_csv_sha256"]
            got_sha = sha256(O / f"_c17_R_{ds}_{tag}_auto_lambda.csv")
            if got_sha != rec_sha:
                integrity_bad.append(f"{ds}/{tag}")
            vp = M.normalize_penalty_factors(pf, p)
            py_lmax = M.compute_lambda_max(null.grad, vp, std.ju, alpha=1.0)
            rel = abs(py_lmax - lam_R[0]) / abs(lam_R[0])
            cls = lmax_class(rel)
            counts_lmax[cls] = counts_lmax.get(cls, 0) + 1
            seq = M.make_lambda_sequence(py_lmax, 100, flmin)
            geom = {
                "n": int(seq.size),
                "first_rel_vs_py_lmax": float(abs(seq[0] - py_lmax) / py_lmax),
                "last_rel_vs_target": float(
                    abs(seq[-1] - py_lmax * flmin) / (py_lmax * flmin)),
                "strictly_decreasing": bool(np.all(np.diff(seq) < 0)),
                "ratio_dev_max": float(
                    np.max(np.abs((seq[1:] / seq[:-1])
                                  / (flmin ** (1.0 / 99.0)) - 1.0))),
            }
            Kc = min(lam_R.size, 100)
            pr = np.abs(seq[:Kc] - lam_R[:Kc]) / np.abs(lam_R[:Kc])
            bad = np.flatnonzero(pr > REL_MATCH)
            first_m = int(bad[0]) if bad.size else None
            if first_m == 0:
                gcls = "DIVERGENT_AT_LAMBDA_MAX"
            elif first_m is None:
                gcls = ("MATCH_TOTAL" if lam_R.size == 100
                        else "PREFIX_MATCH_R_EARLY_STOP")
            else:
                gcls = "GRID_CONSTRUCTION_DIVERGENCE"
            counts_grid[gcls] = counts_grid.get(gcls, 0) + 1
            per_case[f"{ds}/{tag}"] = {
                "py_lambda_max": py_lmax,
                "R_lambda_max": float(lam_R[0]),
                "rel_lmax": rel,
                "lmax_classification": cls,
                "K_R": int(lam_R.size),
                "K_py": 100,
                "grid_geometry": geom,
                "grid_classification": gcls,
                "prefix_first_divergence_m": first_m,
                "c17_recorded_lmax_class": c17c["datasets"][ds]["cases"][tag][
                    "python_production"]["classification"],
            }
    # cross-check against the C17 recorded aggregates (audit artifact)
    aud17 = json.loads(
        (O / "phase36_5_c17_lambda_max_penalty_factor_zero_audit.json"
         ).read_text(encoding="utf-8"))
    s17 = aud17.get("classification_summary", {})
    c17_lmax = s17.get("lambda_max", {})
    c17_grid = s17.get("grid", {})
    consistent = (
        counts_lmax.get("MATCH", 0) == c17_lmax.get("MATCH")
        and counts_lmax.get("DIVERGENT", 0) == c17_lmax.get("DIVERGENT")
        and counts_grid.get("MATCH_TOTAL", 0)
        == c17_grid.get("MATCH_TOTAL")
        and counts_grid.get("PREFIX_MATCH_R_EARLY_STOP", 0)
        == c17_grid.get("PREFIX_MATCH_R_EARLY_STOP")
        and counts_grid.get("DIVERGENT_AT_LAMBDA_MAX", 0)
        == c17_grid.get("DIVERGENT_AT_LAMBDA_MAX"))
    mismatched_cases = [
        k for k, v in per_case.items()
        if v["lmax_classification"] != v["c17_recorded_lmax_class"]]
    t2 = {
        "id": "T2",
        "description": ("compute_lambda_max + make_lambda_sequence "
                        "(produccion) vs 22 rejillas R reales de C17"),
        "reference_integrity": {
            "n_checked": 22,
            "mismatches_vs_c17_recorded_sha256": integrity_bad,
        },
        "lmax_counts": counts_lmax,
        "grid_counts": counts_grid,
        "consistent_with_c17_recorded": bool(consistent),
        "per_case_class_mismatches_vs_c17": mismatched_cases,
        "all_grids_geometry_ok": bool(all(
            v["grid_geometry"]["strictly_decreasing"]
            and v["grid_geometry"]["n"] == 100
            and v["grid_geometry"]["ratio_dev_max"] <= 1e-12
            for v in per_case.values())),
        "per_case": per_case,
        "verdict": ("CONFIRMED (limitado): extremos y cuenta correctos "
                    "(K=100, geometrica exacta rel<=1e-12); acuerdo con R "
                    "solo donde lambda.max coincide (14 MATCH); en los 8 "
                    "casos pf=0-efectivo la primera divergencia es m=0."),
    }
    report["tests"]["T2_auto_grid"] = t2
    print(json.dumps({k: t2[k] for k in
                      ("lmax_counts", "grid_counts",
                       "consistent_with_c17_recorded",
                       "per_case_class_mismatches_vs_c17",
                       "all_grids_geometry_ok",
                       "reference_integrity")}, default=str), flush=True)
except Exception:
    report["tests"]["T2_auto_grid"] = {"error": traceback.format_exc()}

# ==================================================================== T2b
t2b = T("T2b", "maxnet opt-in grid vs real H_lambda.csv")
try:
    reg = load_vec(F / "H_reg.csv")
    pres = load_vec(F / "H_p.csv")
    grid_ref = np.atleast_1d(np.loadtxt(F / "H_lambda.csv", delimiter=","))
    grid = M.make_maxnet_lambda_grid(reg, pres)
    rel = np.abs(grid - grid_ref) / np.abs(grid_ref)
    t2b_res = {
        "id": "T2b",
        "reference": "tests/fixtures/phase36_4/H_lambda.csv (real)",
        "K_py": int(grid.size),
        "K_ref": int(grid_ref.size),
        "max_rel_diff": float(rel.max()),
        "first": float(grid[0]),
        "last": float(grid[-1]),
        "bit_exact": bool(np.array_equal(grid, grid_ref)),
        "note": ("Rejilla maxnet (opt-in maxnet_grid=True) es independiente "
                 "de lambda.max: escala mean(reg)*sum(p)/sum(w), 10^4..10^0, "
                 "K=200. Es la UNICA via auto cableada en produccion."),
    }
    report["tests"]["T2b_maxnet_grid"] = t2b_res
    print(json.dumps(t2b_res, default=str)[:500], flush=True)
except Exception:
    report["tests"]["T2b_maxnet_grid"] = {"error": traceback.format_exc()}

# ===================================================================== T3
t3 = T("T3", "early-stop: R truncation geometry vs production")
try:
    c17c = json.loads((O / "_c17_compare.json").read_text(encoding="utf-8"))
    cases_geom = {}
    k_mismatch = 0
    geom_ok = True
    for dn, dv in c17c["datasets"].items():
        flmin = 0.01 if dv["n"] < dv["p"] else 1e-4
        for tag, cv in dv["cases"].items():
            lam = load_vec(O / f"_c17_R_{dn}_{tag}_auto_lambda.csv")
            ratios = lam[1:] / lam[:-1]
            alf = float(ratios[0])
            dev = float(np.max(np.abs(ratios / alf - 1.0)))
            alf_target = flmin ** (1.0 / 99.0)
            alf_rel = abs(alf / alf_target - 1.0)
            fix_ok = bool(lam[0] == np.exp(2 * np.log(lam[1]) - np.log(lam[2])))
            ok = (dev <= 1e-15 and alf_rel <= 1e-12 and fix_ok)
            geom_ok = geom_ok and ok
            if lam.size != 100:
                k_mismatch += 1
            cases_geom[f"{dn}/{tag}"] = {
                "K_R": int(lam.size), "flmin": flmin,
                "alf_measured": alf, "alf_vs_flmin_pow_1_99_rel": alf_rel,
                "ratio_const_dev": dev, "fix_lam_identity": fix_ok,
                "geometry_ok": ok,
            }
    t3 = {
        "id": "T3",
        "description": ("geometria de la rejilla R y parada temprana vs "
                        "make_lambda_sequence de produccion"),
        "reference": "22 _c17_R_<ds>_<tag>_auto_lambda.csv (reales)",
        "per_case": cases_geom,
        "all_geometry_ok": bool(geom_ok),
        "n_cases_K_lt_100_in_R": k_mismatch,
        "production_K": "siempre el nlambda solicitado (100); sin truncado",
        "structural_gap_count": k_mismatch,
        "early_stop_criterion": {
            "status": "NOT_DETERMINED",
            "reason": ("El criterio de parada de R (dev/df interna, "
                       "fdev por defecto) NO esta reverse-engineered "
                       "(limitacion C17) y produccion no lo implementa: "
                       "no hay implementacion que caracterizar ni "
                       "referencia R de la progresion de dev por lambda "
                       "que permita discriminar un candidato."),
            "blocked_on": ("dump R de dev explicada por lambda del run auto "
                           "o implementacion candidata del criterio"),
        },
        "verdict": ("CONFIRMED: geometria exacta lambda_m=lambda.max*"
                    "flmin^(m/99) con alf calculado sobre K planificada=100 "
                    "aunque R trunque (15/22 casos K<100; los 7 de H tienen "
                    "K=100). NOT_IMPLEMENTED: early-stop en produccion "
                    "(K=100 siempre). NOT_DETERMINED: el criterio de corte."),
    }
    report["tests"]["T3_early_stop"] = t3
    print(json.dumps({k: t3[k] for k in ("all_geometry_ok",
                                         "n_cases_K_lt_100_in_R",
                                         "structural_gap_count",
                                         "early_stop_criterion")}, default=str),
          flush=True)
except Exception:
    report["tests"]["T3_early_stop"] = {"error": traceback.format_exc()}

# ===================================================================== T4
t4 = T("T4", "pf=0 cases are not silently treated as null-model cases")
try:
    # (A) lambda.max layer: production null-model vs real R auto lambda.max
    zero_cases = {"H": ("B", "C", "E", "Epos"), "C15": ("B", "C", "E", "Epos")}
    a_res = {}
    for ds, tags in zero_cases.items():
        if ds == "H":
            Xd = load(F / "H_mm.csv")
            yd = load_vec(F / "H_p.csv")
            wd = load_vec(F / "H_w.csv")
        else:
            Xd = load(O / "_c15_X.csv")
            yd = load_vec(O / "_c15_y.csv")
            wd = load_vec(O / "_c15_w.csv")
        p = Xd.shape[1]
        wn = wd / wd.sum()
        std = M.weighted_standardize(Xd, wn, intr=True, isd=False)
        null = M.compute_null_state(std.Xs, yd, wn, has_intercept=True)
        for tag in tags:
            pf = load_vec(O / f"_c17_{ds}_pf_{tag}.csv")
            lam_R = load_vec(O / f"_c17_R_{ds}_{tag}_auto_lambda.csv")
            vp = M.normalize_penalty_factors(pf, p)
            py_lmax = M.compute_lambda_max(null.grad, vp, std.ju, alpha=1.0)
            rel = abs(py_lmax - lam_R[0]) / abs(lam_R[0])
            a_res[f"{ds}/{tag}"] = {"py_null_model": py_lmax,
                                    "R_observed": float(lam_R[0]),
                                    "rel": rel}
    rels = [v["rel"] for v in a_res.values()]
    t4 = {
        "id": "T4",
        "A_lambda_max_layer": {
            "cases": a_res,
            "all_divergent": bool(all(r > REL_NRD for r in rels)),
            "rel_range": [float(min(rels)), float(max(rels))],
            "meaning": ("Si la politica auto usara compute_lambda_max "
                        "(modelo nulo), los 8 casos pf=0-efectivo "
                        "divergirian de glmnet (que recalcula el ajuste "
                        "libre antes de lambda.max). Politica propuesta: "
                        "NO declarar equivalencia; opcion libre-primero o "
                        "rechazo explicito."),
        },
    }
except Exception:
    report["tests"]["T4_pf_zero"] = {"error": traceback.format_exc()}
    t4 = None

# (B) solver layer: pf=0 column behaves as free (not null-model) when an
# explicit real R grid is supplied
if t4 is not None:
    try:
        Xs_ = load(O / "_c17_SYN_X.csv")
        ys_ = load_vec(O / "_c17_SYN_y.csv")
        ws_ = load_vec(O / "_c17_SYN_w.csv")
        pfB = load_vec(O / "_c17_SYN_pf_B.csv")
        lamB = load_vec(O / "_c17_R_SYN_B_auto_lambda.csv")
        BR = load(O / "_c17_R_SYN_B_auto_beta.csv")
        sol = M.GlmnetL1CD(alpha=1.0, thresh=1e-7, standardize=False,
                           intercept=True, max_passes=100000, pmin=1e-16)
        sol.fit(Xs_, ys_, lamB, sample_weight=ws_, penalty_factor=pfB)
        Bpy = np.vstack([r.beta_final for r in sol.lambda_records_])
        free_col = Bpy[:, 0]
        t4["B_solver_layer"] = {
            "case": "SYN/B (pf=(0,1,1,1)) sobre la rejilla R real",
            "vp0_is_zero": bool(sol.penalty_vp_[0] == 0.0),
            "n_records_equals_grid": bool(
                len(sol.lambda_records_) == lamB.size),
            "free_column_nonzero_at_any_lambda": bool(
                np.any(free_col != 0.0)),
            "free_column_all_zero": bool(np.all(free_col == 0.0)),
            "free_col_final_value": float(free_col[-1]),
            "R_free_col_final_value": float(BR[-1, 0]),
            "free_col_max_abs_diff_vs_R": float(
                np.max(np.abs(free_col - BR[:, 0]))),
            "all_converged": bool(all(r.converged
                                      for r in sol.lambda_records_)),
            "meaning": ("El solver NO convierte pf=0 en caso nulo ni en "
                        "exclusion: la columna libre evoluciona y reproduce "
                        "la columna libre de R en la rejilla real "
                        "(trayectoria C17=MATCH para SYN/B)."),
        }
        report["tests"]["T4_pf_zero"] = t4
        print(json.dumps(
            {"A_rel_range": t4["A_lambda_max_layer"]["rel_range"],
             "A_all_divergent": t4["A_lambda_max_layer"]["all_divergent"],
             "B": {k: t4["B_solver_layer"][k] for k in
                   ("vp0_is_zero", "free_column_all_zero",
                    "free_col_max_abs_diff_vs_R",
                    "n_records_equals_grid")}}, default=str), flush=True)
    except Exception:
        report["tests"]["T4_pf_zero"] = {"A_part": t4,
                                         "error": traceback.format_exc()}


# ===================================================================== T5
t5 = T("T5", "pf=Inf: current production behavior vs R contract")
try:
    probes = {}
    with np.errstate(invalid="ignore"):
        try:
            vpinf = M.normalize_penalty_factors(
                np.array([np.inf, 1.0, 1.0, 1.0]), 4)
            probes["normalize_inf"] = {
                "vp": [repr(float(v)) for v in vpinf],
                "nan_count": int(np.sum(np.isnan(vpinf))),
                "raised": None,
            }
        except Exception as exc:  # noqa: BLE001
            probes["normalize_inf"] = {"raised": repr(exc)}
    try:
        M.normalize_penalty_factors(np.array([-1.0, 1.0, 1.0, 1.0]), 4)
        probes["normalize_negative"] = {"raised": None}
    except Exception as exc:  # noqa: BLE001
        probes["normalize_negative"] = {"raised": repr(exc)}

    # fit behavior with pf=Inf over the real SYN/A grid (bounded max_passes)
    Xs_ = load(O / "_c17_SYN_X.csv")
    ys_ = load_vec(O / "_c17_SYN_y.csv")
    ws_ = load_vec(O / "_c17_SYN_w.csv")
    lamA = load_vec(O / "_c17_R_SYN_A_auto_lambda.csv")
    pf_inf = np.ones(Xs_.shape[1], dtype=float)
    pf_inf[0] = np.inf
    fit_probe = {}
    try:
        sol = M.GlmnetL1CD(alpha=1.0, thresh=1e-7, standardize=False,
                           intercept=True, max_passes=20, pmin=1e-16)
        with np.errstate(invalid="ignore"):
            sol.fit(Xs_, ys_, lamA, sample_weight=ws_, penalty_factor=pf_inf)
        B = np.vstack([r.beta_final for r in sol.lambda_records_])
        fit_probe = {
            "raised": None,
            "n_records": int(len(sol.lambda_records_)),
            "nan_in_beta": int(np.isnan(B).sum()),
            "converged": bool(sol.converged_),
            "vp": [repr(float(v)) for v in getattr(sol, "penalty_vp_", [])],
        }
    except Exception as exc:  # noqa: BLE001
        fit_probe = {"raised": repr(exc)}

    # R evidence recorded in C17 (real run output; file is UTF-16LE BOM)
    out_txt = (O / "_c17_r_auto.out").read_text(encoding="utf-16")
    inf_lines = [ln.strip() for ln in out_txt.splitlines()
                 if "inf_vs_exclude" in ln]
    aud = json.loads(
        (O / "phase36_5_c17_lambda_max_penalty_factor_zero_audit.json"
         ).read_text(encoding="utf-8"))
    f7 = next(f for f in aud["r_lambda_max_findings"] if f["id"] == "F7")
    t5 = {
        "id": "T5",
        "production_behavior": probes,
        "fit_with_pf_Inf": fit_probe,
        "R_reference": {
            "source": "_c17_r_auto.out (run real glmnet 4.1.10)",
            "lines": inf_lines,
            "C17_F7": {"status": f7["status"], "finding": f7["finding"]},
        },
        "contract": {
            "pyenmeval_documented": ("penalty_factor: vector 'reg' crudo "
                                     "maxnet; Inf no documentado en la API"),
            "r_glmnet": "Inf == exclude (CONFIRMED C17 F7)",
            "maxnet_source": ("maxnet regfun devuelve valores finitos "
                              "positivos; Inf no emitido (C17/B2)"),
        },
        "verdict": ("DEFECT CONFIRMED: normalize_penalty_factors produce "
                    "vp=NaN silencioso con Inf; el fit no lo rechaza. "
                    "Politica propuesta: NOT_SUPPORTED (validar/rechazar "
                    "Inf explicitamente) hasta fase correctiva."),
    }
    report["tests"]["T5_pf_inf"] = t5
    print(json.dumps({"normalize_inf": probes.get("normalize_inf"),
                      "fit_probe": fit_probe,
                      "r_lines_found": len(inf_lines)}, default=str)[:600],
          flush=True)
except Exception:
    report["tests"]["T5_pf_inf"] = {"error": traceback.format_exc()}




# ===================================================================== T6
t6 = T("T6", "intercept/standardize vs real C14 R dumps + auto-lambda gaps")
try:
    H_X = load(F / "H_mm.csv")
    H_y = load_vec(F / "H_p.csv")
    H_w = load_vec(F / "H_w.csv")
    H_grid = np.atleast_1d(np.loadtxt(F / "H_lambda.csv", delimiter=","))
    CASES = [("A_TT", True, True), ("B_TF", True, False),
             ("C_FT", False, True), ("D_FF", False, False)]
    results = {}
    for tag, intr, stdf in CASES:
        R_beta = np.atleast_2d(load(O / f"_c14_R_{tag}_beta.csv"))
        R_a0 = np.atleast_1d(load_vec(O / f"_c14_R_{tag}_a0.csv"))
        R_eta = np.atleast_2d(load(O / f"_c14_R_{tag}_eta.csv"))
        meta = {}
        for ln in (O / f"_c14_R_{tag}_meta.txt").read_text().splitlines():
            if "=" in ln:
                k, v = ln.split("=", 1)
                meta[k.strip()] = v.strip()
        s = M.GlmnetL1CD(alpha=1.0, thresh=1e-7, standardize=stdf,
                         intercept=intr, max_passes=100000, pmin=1e-16)
        s.fit(H_X, H_y, H_grid, sample_weight=H_w)
        xs = s.standardization_.xs
        xm = s.standardization_.xm
        Xsm = s.standardization_.Xs
        b_std = np.vstack([r.beta_final for r in s.lambda_records_])
        b_orig = b_std / xs
        b0v = np.array([r.b0_final for r in s.lambda_records_])
        if intr:
            a0_map = b0v - (xm[:, None] * b_orig.T).sum(axis=0)
            d_a0 = float(np.max(np.abs(a0_map - R_a0)))
            a0_info = {"a0_mapped_max_abs_delta": d_a0,
                       "a0_match": bool(d_a0 <= AUDIT_TOL)}
        else:
            a0_info = {"R_a0_is_zero": bool(np.all(R_a0 == 0.0)),
                       "py_b0_all_zero": bool(np.all(b0v == 0.0)),
                       "py_b0_max_abs": float(np.max(np.abs(b0v)))}
        d_beta = float(np.max(np.abs(b_orig - R_beta)))
        eta_py = np.column_stack(
            [b0v[m] + Xsm @ b_std[m] for m in range(H_grid.size)])
        d_eta = float(np.max(np.abs(eta_py - R_eta)))
        sp_py = [set(np.flatnonzero(b_orig[m]).tolist())
                 for m in range(H_grid.size)]
        sp_R = [set(np.flatnonzero(R_beta[m]).tolist())
                for m in range(H_grid.size)]
        n_sup = sum(1 for m in range(H_grid.size) if sp_py[m] == sp_R[m])
        results[tag] = {
            "intercept": intr, "standardize": stdf,
            "d_beta_path": d_beta, "d_eta_path": d_eta,
            "beta_match_1e9": bool(d_beta <= AUDIT_TOL),
            "eta_match_1e9": bool(d_eta <= AUDIT_TOL),
            "a0": a0_info,
            "n_support_match": n_sup, "n_lambdas": int(H_grid.size),
            "R_npasses": int(meta.get("npasses", "nan")),
            "py_passes": int(s.passes_),
            "passes_match": int(s.passes_) == int(meta.get("npasses", "-1")),
            "py_all_converged": bool(all(r.converged
                                         for r in s.lambda_records_)),
        }
    t6 = {
        "id": "T6",
        "reference": "_c14_R_<tag>_{beta,a0,eta}.csv (real glmnet 4.1.10)",
        "tolerance": AUDIT_TOL,
        "matrix_results": results,
        "all_beta_match": bool(all(v["beta_match_1e9"]
                                   for v in results.values())),
        "all_eta_match": bool(all(v["eta_match_1e9"]
                                  for v in results.values())),
    }
except Exception:
    report["tests"]["T6_intercept_standardize"] = {"error":
                                                   traceback.format_exc()}
    t6 = None

# (b) dependence of the PRODUCTION auto-lambda primitives on the two flags;
# there is NO real R automatic-grid reference under standardize=TRUE or
# intercept=FALSE, so the comparison against R stays NOT_DETERMINED.
if t6 is not None:
    try:
        wn = H_w / H_w.sum()
        vp196 = M.normalize_penalty_factors(np.ones(H_X.shape[1]), H_X.shape[1])
        vals = {}
        for intr in (True, False):
            for stdf in (False, True):
                std = M.weighted_standardize(H_X, wn, intr=intr, isd=stdf)
                null = M.compute_null_state(std.Xs, H_y, wn,
                                            has_intercept=intr)
                vals[f"intercept={intr},standardize={stdf}"] = float(
                    M.compute_lambda_max(null.grad, vp196, std.ju,
                                         alpha=1.0))
        t6["auto_lambda_max_dependence"] = {
            "py_values_uniform_pf_H": vals,
            "varies_with_flags": bool(
                len({repr(v) for v in vals.values()}) > 1),
            "vs_R_auto": "NOT_DETERMINED",
            "blocked_on": ("no existe run R auto (sin lambda) con "
                           "standardize=TRUE ni con intercept=FALSE: "
                           "C13/C14 usan rejilla explicita de 200"),
        }
        t6["verdict"] = ("CONFIRMED con rejilla explicita H (4 combos "
                         "intercept x standardize vs dumps R reales, "
                         "tolerancia 1e-9 heredada de C14). "
                         "NOT_DETERMINED: lambda.max automatico bajo "
                         "standardize=TRUE / intercept=FALSE (sin "
                         "referencia R).")
        report["tests"]["T6_intercept_standardize"] = t6
        print(json.dumps({k: t6[k] for k in ("all_beta_match",
                                             "all_eta_match",
                                             "auto_lambda_max_dependence")
                          if k in t6}, default=str)[:800], flush=True)
    except Exception:
        report["tests"]["T6_intercept_standardize"] = {
            "matrix_part": t6, "error": traceback.format_exc()}



# =============================================== static implementation state
src_em = (ROOT / "pyenmeval" / "enmevaluate.py").read_text(encoding="utf-8")
src_mm = (ROOT / "pyenmeval" / "maxnet_model.py").read_text(encoding="utf-8")
report["static_wiring"] = {
    "enmevaluate_occurrences": {
        "lambdas": src_em.count("lambdas"),
        "penalty_factor": src_em.count("penalty_factor"),
        "maxnet_grid": src_em.count("maxnet_grid"),
        "GlmnetL1CD": src_em.count("GlmnetL1CD"),
    },
    "maxnet_model_default_solver": "sklearn",
    "note": ("ENMevaluate._train_maxent construye MaxNetModel(sin solver) "
             "-> backend sklearn; la politica de lambdas es inalcanzable "
             "desde ENMevaluate hoy. La politica glmnet solo aplica a "
             "usos DIRECTOS de MaxNetModel(solver='glmnet') o "
             "GlmnetL1CD."),
    "lambdas_None_paths": [
        "MaxNetModel.fit(lambdas=None, maxnet_grid=False) -> ValueError "
        "(contrato 36.5-A)",
        "MaxNetModel.fit(lambdas=None, maxnet_grid=True) -> rejilla "
        "maxnet 0.1.4 (10^4..10^0 * mean(reg) * sum(p)/sum(w), K=200)",
        "GlmnetL1CD.fit(lambdas=None) -> sin guard de tipo: "
        "np.asarray(None, dtype=float) -> [nan] (caracterizado en T1)",
    ],
}

# =============================================== referenced artifact hashes
report["referenced_artifacts_sha256"] = {
    "phase36_5_c17_lambda_max_penalty_factor_zero_audit.json": sha256(
        O / "phase36_5_c17_lambda_max_penalty_factor_zero_audit.json"),
    "_c17_compare.json": sha256(O / "_c17_compare.json"),
    "phase36_5_c14_intercept_standardize_audit.json": sha256(
        O / "phase36_5_c14_intercept_standardize_audit.json"),
    "phase36_5_c16_penalty_factor_zero_audit.json": sha256(
        O / "phase36_5_c16_penalty_factor_zero_audit.json"),
}

# ================================================================= finalize
report["production_sha256_after"] = {f: sha256(ROOT / f)
                                     for f in PROD_FILES}
report["production_unchanged"] = (
    report["production_sha256_before"] == report["production_sha256_after"])
n_err = sum(1 for v in report["tests"].values() if "error" in v)
report["n_tests"] = len(report["tests"])
report["n_tests_with_errors"] = n_err

out = O / "_c18_charact.json"
out.write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
print("\nWROTE", out)
print("production_unchanged =", report["production_unchanged"])
print("tests:", ", ".join(report["tests"].keys()))
print("tests_with_errors =", n_err)


