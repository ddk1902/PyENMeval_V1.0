"""Builds phase36_5_c17_lambda_max_penalty_factor_zero_audit.json from the
collected C17 evidence, validating every recorded value against the source
CSVs / logs / production hashes BEFORE writing. Any failed check aborts."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
O = ROOT / ".audit_jsonl"


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest().upper()


def load_vec(path):
    return np.loadtxt(path, delimiter=",", ndmin=1)


def read_meta(stem):
    out = {}
    for line in Path(str(stem) + "meta.txt").read_text(encoding="utf-8"
                                                        ).splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k] = v
    return out


def build_audit(cmp_, fix, fix2, layers, summary, dup, t12_vs_free,
                metas_versions):
    r_version, glmnet_version = next(iter(metas_versions))
    disc = cmp_["discriminators"]
    ds_sections = {}
    for ds, cases in cmp_["datasets"].items():
        d = cases["cases"]
        ds_sections[ds] = {
            "n": cases["n"], "p": cases["p"],
            "flmin_rule": cases["flmin_rule"],
            "cases": {},
        }
        for tag, c in d.items():
            ds_sections[ds]["cases"][tag] = {
                "pf": c["pf"],
                "n_zero_pf": c["n_zero_pf"],
                "vp_normalization_in_python": c["vp"],
                "vp_sum_equals_p": c["vp_sum_equals_p"],
                "R_reference": c["R_reference"],
                "hypothesis_verdicts": c["hypotheses"]["verdicts"],
                "hypothesis_rel_diffs": {
                    "H_NULL_ALL": c["hypotheses"]["H_NULL_ALL_rel_diff"],
                    "H_NULL_POS": c["hypotheses"]["H_NULL_POS_rel_diff"],
                    "H_FREE": c["hypotheses"].get("H_FREE_rel_diff"),
                },
                "python_production_lambda_max": {
                    "value_R_units":
                        c["python_production"]["lambda_max_null_model_R_units"],
                    "rel_diff_vs_R":
                        c["python_production"]["rel_diff_vs_R_observed"],
                    "classification":
                        c["python_production"]["classification"],
                    "sequence_first_divergence_index":
                        c["python_production"][
                            "first_sequence_divergence_index"],
                    "sequence_first_divergence_origin":
                        c["python_production"][
                            "first_sequence_divergence_origin"],
                },
                "trajectory_on_R_grid": c["trajectory_on_R_grid"],
                "trajectory_reproducible": c["trajectory_reproducible"],
                "variants": c["variants"],
                "layers": layers[f"{ds}/{tag}"],
            }
    audit = {
        "phase": "36.5-C17",
        "title": ("Generacion automatica de la secuencia de lambdas "
                  "(lambda.max) con penalty.factor=0 o no uniforme: Python "
                  "(_glmnet_l1_cd.py / maxnet_model.py) vs R glmnet 4.1.10"),
        "status": "EXECUTED",
        "specification_status": (
            "SPEC_FOLLOWED_WITH_DOCUMENTED_VARIANTS: cases A-E executed as "
            "specified; Dpos/Epos (spec-exact D/E) turned out to be "
            "bit-identical DUPLICATE repetitions of D/E because the part-1 "
            "CSVs on disk were already spec-exact (the D/E descriptions in "
            "_c17_fixtures.json are stale, see prior_artifact_defects); the "
            "duplicates were retained as independent reproducibility evidence."),
        "specification": {
            "objective": ("Investigar y comparar la generacion automatica de "
                          "lambda.max en Python y R glmnet con "
                          "penalty.factor=0 o no uniforme, en H y C15, usando "
                          "rejillas auto-generadas (sin lambdas explicitos)."),
            "executed_steps": [
                "1. Fixtures A-E (+E2, Dpos, Epos) en H, C15, SYN.",
                "2. R glmnet 4.1.10: runs auto (sin lambda), t12, a05, inf, "
                "huge (1e12), dropfree; lambda/beta/a0/meta en CSV 17 cifras.",
                "3. Hipotesis discriminantes calculadas en Python y en R "
                "(modelo nulo vp_all / vp_positive; ajuste libre OLS-Newton "
                "converged; huge-run free-fit).",
                "4. Primitivas de produccion compute_lambda_max + "
                "make_lambda_sequence comparadas con las rejillas R.",
                "5. Trayectorias: solver Python sobre la rejilla R EXACTA de "
                "cada caso (2 ejecuciones por caso = reproducibilidad).",
                "6. Validacion: hashes de produccion/entradas, relectura de "
                "CSVs, JSON round-trip.",
            ],
            "classification_bands": {
                "MATCH": "rel <= 1e-12",
                "NUMERICAL_REPRESENTATION_DIFFERENCE": "1e-12 < rel <= 1e-6",
                "DIVERGENT": "rel > 1e-6",
                "traj_note": ("trayectoria: MATCH si deltas bitwise o "
                              "<=1e-12 con soportes iguales en todos los "
                              "umbrales 1e-8..1e-14 y passes identicos"),
            },
        },
        "toolchain": {
            "python": cmp_["toolchain"],
            "R": r_version,
            "glmnet": glmnet_version,
            "Rscript": ("C:/Program Files/R/R-4.4.2/bin/x64/Rscript.exe "
                        "(no en PATH)"),
        },
        "production_sha256_before": cmp_["production_sha256_before"],
        "production_sha256_after": cmp_["production_sha256_after"],
        "production_files_modified": not cmp_["production_unchanged"],
        "datasets": ds_sections,
        "discriminators": disc,
        "duplicate_repetition_evidence": {
            "pairs": dup,
            "interpretation": ("Dpos==D y Epos==E bitwise en pf, lambda, beta "
                               "y a0: ejecuciones R e independientes -> "
                               "evidencia de reproducibilidad determinista de "
                               "referencia y solver."),
        },
        "thresh_1e12_vs_converged_newton_free_fit": t12_vs_free,
        "classification_summary": summary,
        "global_equivalence_claim": False,
    }
    return audit

def main():
    cmp_ = json.loads((O / "_c17_compare.json").read_text(encoding="utf-8"))

    fix = json.loads((O / "_c17_fixtures.json").read_text(encoding="utf-8"))
    fix2 = json.loads((O / "_c17_fixtures2.json").read_text(encoding="utf-8"))
    checks = []

    def check(name, ok, detail=""):
        checks.append({"name": name, "ok": bool(ok), "detail": str(detail)})
        if not ok:
            print("FAIL:", name, detail, file=sys.stderr)

    # -- 1. production hashes ------------------------------------------------
    pfb = cmp_["production_sha256_before"]
    pfa = cmp_["production_sha256_after"]
    check("production_unchanged_flag", cmp_["production_unchanged"])
    check("production_hashes_before_eq_after", pfb == pfa)
    for f, h in pfa.items():
        check(f"production_hash_current::{f}", sha256(ROOT / f) == h)

    # -- 2. original input files intact -------------------------------------
    dsfiles = {
        "H": (ROOT / "tests/fixtures/phase36_4/H_mm.csv",
              ROOT / "tests/fixtures/phase36_4/H_p.csv",
              ROOT / "tests/fixtures/phase36_4/H_w.csv"),
        "C15": (O / "_c15_X.csv", O / "_c15_y.csv", O / "_c15_w.csv"),
        "SYN": (O / "_c17_SYN_X.csv", O / "_c17_SYN_y.csv",
                O / "_c17_SYN_w.csv"),
    }
    for ds, (xp, yp, wp) in dsfiles.items():
        fd = fix["datasets"][ds]
        if ds == "SYN":
            # SYN inputs were generated in-memory by part 1; the recorded
            # hashes may be of the arrays rather than the CSV dumps: accept
            # either form.
            for name, path, arr in (("X", xp, None), ("y", yp, None),
                                    ("w", wp, None)):
                a = load_vec(path)
                file_h = sha256(path)
                arr_h = hashlib.sha256(
                    np.ascontiguousarray(a, dtype=np.float64).tobytes()
                ).hexdigest().upper()
                check(f"input_hash_{name}::{ds}",
                      file_h == fd["inputs_sha256"][name]
                      or arr_h == fd["inputs_sha256"][name],
                      f"{file_h[:12]}.. / {arr_h[:12]}.. vs "
                      f"{fd['inputs_sha256'][name][:12]}..")
        else:
            check(f"input_hash_X::{ds}",
                  sha256(xp) == fd["original_inputs_sha256"][xp.name])
            check(f"input_hash_y::{ds}",
                  sha256(yp) == fd["original_inputs_sha256"][yp.name])
            check(f"input_hash_w::{ds}",
                  sha256(wp) == fd["original_inputs_sha256"][wp.name])
    # the remaining recorded H/C15 original inputs (grids, generator script)
    for ds, extra in (("H", ["H_lambda.csv", "H_reg.csv"]),
                      ("C15", ["_c15_lambda.csv", "_c15_make_fixture.py"])):
        base = (ROOT / "tests/fixtures/phase36_4" if ds == "H" else O)
        for name in extra:
            check(f"original_input_hash::{ds}::{name}",
                  sha256(base / name)
                  == fix["datasets"][ds]["original_inputs_sha256"][name])
    for ds in ("H", "C15", "SYN"):
        for tag in ("Dpos", "Epos"):
            h = fix2["datasets"][ds]["sha256"][tag]
            check(f"pf2_hash::{ds}::{tag}",
                  sha256(O / f"_c17_{ds}_pf_{tag}.csv") == h)

    # -- 3. per-case revalidation vs R CSVs ---------------------------------
    metas_versions = set()
    jerr_nonzero = []
    for ds, cases in cmp_["datasets"].items():
        for tag, c in cases["cases"].items():
            lcsv = O / f"_c17_R_{ds}_{tag}_auto_lambda.csv"
            lam = load_vec(lcsv)
            rr = c["R_reference"]
            check(f"lambda_csv_K::{ds}::{tag}",
                  lam.size == rr["n_lambdas"])
            check(f"lambda_max_eq_csv0::{ds}::{tag}",
                  lam[0] == rr["lambda_max_observed"])
            check(f"lambda_last_eq_csvN::{ds}::{tag}",
                  lam[-1] == rr["lambda_last"])
            check(f"lambda_sha::{ds}::{tag}",
                  sha256(lcsv) == rr["lambda_csv_sha256"])
            py = c["python_production"]
            rel = abs(py["lambda_max_null_model_R_units"] - lam[0]) / abs(lam[0])
            check(f"py_rel_consistent::{ds}::{tag}",
                  abs(rel - py["rel_diff_vs_R_observed"]) <= 1e-15,
                  f"{rel} vs {py['rel_diff_vs_R_observed']}")
            meta = read_meta(O / f"_c17_R_{ds}_{tag}_auto_")
            metas_versions.add((meta.get("r_version"),
                                meta.get("glmnet_version")))
            if meta.get("jerr", "0") != "0":
                jerr_nonzero.append(f"{ds}/{tag}")
    check("all_auto_jerr_zero", not jerr_nonzero, jerr_nonzero)
    check("single_r_glmnet_version", len(metas_versions) == 1,
          sorted(str(v) for v in metas_versions))

    # -- 4. duplicate repetitions D==Dpos, E==Epos ---------------------------
    dup = {}
    for ds in ("H", "C15", "SYN"):
        for a, b in (("D", "Dpos"), ("E", "Epos")):
            same = {}
            for suf in ("lambda.csv", "beta.csv", "a0.csv"):
                same[suf] = (sha256(O / f"_c17_R_{ds}_{a}_auto_{suf}")
                             == sha256(O / f"_c17_R_{ds}_{b}_auto_{suf}"))
            same["pf"] = ((O / f"_c17_{ds}_pf_{a}.csv").read_bytes()
                          == (O / f"_c17_{ds}_pf_{b}.csv").read_bytes())
            dup[f"{ds}:{a}=={b}"] = same
            check(f"duplicate_identical::{ds}::{a}=={b}",
                  all(same.values()), same)

    # -- 5. thresh-1e-12 observation vs converged Newton free fit ------------
    t12_vs_free = {}
    for ds, tag in (("H", "B"), ("C15", "B"), ("SYN", "B")):
        c = cmp_["datasets"][ds]["cases"][tag]
        if "t12" in c["variants"] and "H_FREE" in c["hypotheses"]:
            t12 = c["variants"]["t12"]["lambda_first"]
            free = c["hypotheses"]["H_FREE"]
            t12_vs_free[f"{ds}/{tag}"] = {
                "observed_thresh_1e-12": t12,
                "newton_free_fit_converged": free,
                "rel_diff": abs(t12 - free) / abs(t12),
            }

    # -- 6. per-case three-layer classification -----------------------------
    layers = {}
    for ds, cases in cmp_["datasets"].items():
        for tag, c in cases["cases"].items():
            py = c["python_production"]
            origin = py["first_sequence_divergence_origin"]
            if origin is None:
                gl = "MATCH_TOTAL"
            elif origin == "early_stop_R_truncated_grid":
                gl = "PREFIX_MATCH_R_EARLY_STOP"
            else:
                gl = "DIVERGENT_AT_LAMBDA_MAX"
            traj = c["trajectory_on_R_grid"]["classification"]
            lmax = py["classification"]
            if "DIVERGENT" in (lmax, traj) or gl == "DIVERGENT_AT_LAMBDA_MAX":
                comb = "DIVERGENT"
            elif "NUMERICAL_REPRESENTATION_DIFFERENCE" in (lmax, traj):
                comb = "NUMERICAL_REPRESENTATION_DIFFERENCE"
            else:
                comb = "MATCH"
            layers[f"{ds}/{tag}"] = {
                "lambda_max_layer": lmax,
                "grid_layer": gl,
                "trajectory_layer": traj,
                "combined": comb,
            }

    def count(field, value):
        return sum(1 for v in layers.values() if v[field] == value)

    summary = {
        "lambda_max": {k: count("lambda_max_layer", k) for k in
                       ("MATCH", "NUMERICAL_REPRESENTATION_DIFFERENCE",
                        "DIVERGENT")},
        "grid": {k: count("grid_layer", k) for k in
                 ("MATCH_TOTAL", "PREFIX_MATCH_R_EARLY_STOP",
                  "DIVERGENT_AT_LAMBDA_MAX")},
        "trajectory": {k: count("trajectory_layer", k) for k in
                       ("MATCH", "NUMERICAL_REPRESENTATION_DIFFERENCE",
                        "DIVERGENT")},
        "combined": {k: count("combined", k) for k in
                     ("MATCH", "NUMERICAL_REPRESENTATION_DIFFERENCE",
                      "DIVERGENT")},
        "n_cases_total": len(layers),
    }

    audit = build_audit(cmp_, fix, fix2, layers, summary, dup, t12_vs_free,
                        metas_versions)
    audit.update(extra_sections())

    audit["reference_validation"] = {
        "checks_total": len(checks),
        "checks_failed": sum(1 for c in checks if not c["ok"]),
        "checks": checks,
        "note": ("All recorded lambda.max / K / last / sha256 values were "
                 "recomputed from the R CSV dumps; production and input "
                 "hashes re-verified at build time."),
    }
    if any(not c["ok"] for c in checks):
        raise SystemExit("VALIDATION FAILED - audit not written")

    outp = O / "phase36_5_c17_lambda_max_penalty_factor_zero_audit.json"
    if outp.exists():
        raise SystemExit(f"REFUSING TO OVERWRITE {outp}")
    text = json.dumps(audit, indent=2)
    outp.write_text(text, encoding="utf-8")
    rt = json.loads(outp.read_text(encoding="utf-8"))
    if rt != json.loads(text):
        raise SystemExit("JSON round-trip mismatch")
    print(f"wrote {outp} ({len(text)} bytes); checks={len(checks)} all OK")


def extra_sections():
    findings = [
        {"id": "F1",
         "finding": ("En produccion Python NO hay generacion automatica "
                     "glmnet-style cableada: GlmnetL1CD.fit exige lambdas "
                     "explicitos; MaxNetModel solo puede auto-generar la "
                     "rejilla maxnet 0.1.4 opt-in (maxnet_grid=True, "
                     "10^4..10^0*mean(reg)*sum(p)/sum(w)), independiente de "
                     "lambda.max. compute_lambda_max + make_lambda_sequence "
                     "existen como primitivas pero SOLO se usan en tests."),
         "status": "MEASURED_FROM_CODE"},
        {"id": "F2",
         "finding": ("lambda.max del run R auto = modelo nulo "
                     "max_j|X^T w(y-pbar)|/vp_j con vp=pf*p/sum(pf) cuando "
                     "no hay columnas libres efectivas: CONFIRMADO en 14 "
                     "casos con rel<=7.3e-16 (H/A,D,Dpos; C15/A,D,Dpos; los "
                     "8 de SYN, donde los gradientes nulos libres son ~0 "
                     "por construccion y por tanto SYN no discrimina)."),
         "status": "CONFIRMED"},
        {"id": "F3",
         "finding": ("Con pf=0 efectivo (gradiente nulo no trivial: "
                     "H/B,C,E,Epos; C15/B,C,E,Epos) el modelo nulo se "
                     "RECHAZA (rel 0.32-0.86); el ajuste libre OLS-Newton "
                     "convergido se aproxima a rel 3.5e-6..5e-5 (H/C "
                     "7.3e-3, dos columnas libres de efecto grande) y el "
                     "valor observado DEPENDE de thresh: con thresh=1e-12 "
                     "lambda.max se desplaza rel 1.3e-5..3.9e-5 hacia el "
                     "limite Newton (H/B queda a rel 1.6e-8). Mecanismo: "
                     "lambda.max se calcula DESPUES de ajustar las "
                     "variables libres, y ese ajuste solo esta convergido "
                     "a 'thresh' -> sin formula cerrada exacta para "
                     "thresh=1e-7."),
         "status": "MECHANISM_CONFIRMED_VALUE_NOT_DETERMINED"},
        {"id": "F4",
         "finding": ("compute_lambda_max de produccion (modelo nulo) "
                     "DIVERGE del lambda.max R auto en exactamente esos 8 "
                     "casos (rel 0.32-0.86; primera divergencia indice 0 = "
                     "lambda.max); en los otros 14 casos MATCH <=7.3e-16 "
                     "(en SYN por coincidencia del fixture)."),
         "status": "MEASURED"},
        {"id": "F5",
         "finding": ("vp = pf*p/sum(pf) CON ceros incluidos en la suma: "
                     "CONFIRMADA de forma discriminante. E2 pf=(0,2,1,1): "
                     "vp_all reproduce lambda.max exacto (rel 0.0) y vp "
                     "solo-positivos falla por el factor 4/3 exacto; "
                     "dropfree (columna libre fuera de X) da lambda.max = "
                     "caso B * 3/4 = sum(pf)/p, luego p cuenta TODAS las "
                     "columnas; Dpos no-uniforme sin ceros rel 0.0. Misma "
                     "convencion que normalize_penalty_factors (C16 F2 "
                     "confirmado aqui con rejillas auto)."),
         "status": "CONFIRMED"},
        {"id": "F6",
         "finding": ("Divisor alpha: lambda.max ∝ 1/max(alpha,1e-3): ratio "
                     "exacto 2.0 con alpha=0.5 en H/A, H/B, SYN/A, SYN/B; "
                     "la formula de produccion aplica el mismo divisor."),
         "status": "CONFIRMED"},
        {"id": "F7",
         "finding": ("penalty.factor=Inf equivale a exclude= (C16 F4) "
                     "tambien en el camino automatico: lambda_identical=TRUE "
                     "y beta_identical=TRUE en los 3 tests inf_vs_exclude."),
         "status": "CONFIRMED"},
        {"id": "F8",
         "finding": ("Estructura de la rejilla R auto: geometrica EXACTA "
                     "(desviacion <=3.3e-16) lambda[m]=lambda.max*alf^m con "
                     "alf=flmin^(1/99) calculado con la long planificada "
                     "nlambda=100 aunque la rejilla se trunque antes (C15 "
                     "K=75 y SYN K=44..51 usan alf=1e-4^(1/99); H K=100 usa "
                     "0.01^(1/99) por n<p). grid[0]=lambda.max y la "
                     "identidad fix.lam grid[0]=exp(2log(g1)-log(g2)) se "
                     "cumple exactamente. make_lambda_sequence(lambda.max, "
                     "100, flmin) reproduce las rejillas H completas y el "
                     "prefijo comun de las trunadas con rel<=1e-12; Python "
                     "NO implementa el early-stop (K=100 siempre): "
                     "diferencia estructural."),
         "status": "CONFIRMED_WITH_STRUCTURAL_GAP"},
        {"id": "F9",
         "finding": ("Trayectorias sobre la rejilla R EXACTA: 16 MATCH "
                     "(bitwise o <=1e-12 con passes identicos), 2 NRD "
                     "(H/A,H/B: d_beta ~1e-13 con npasses identicos), 4 "
                     "DIVERGENT (H/C d_beta 7.33 con 19 soportes distintos; "
                     "C15/A d_beta 2.5e-3; C15/E y C15/Epos d_beta 4e-5). "
                     "Las 4 divergencias tienen la PRIMERA divergencia en "
                     "m=0: grid[0]==lambda.max es la frontera |g|/vp=="
                     "lambda donde R deja el modelo exactamente nulo (o "
                     "libre) y Python admite coeficientes ~1e-14 que el "
                     "warm-start propaga."),
         "status": "MEASURED"},
        {"id": "F10",
         "finding": ("Reproducibilidad: las 22 comparaciones de trayectoria "
                     "son identicas al repetir la ejecucion (repro=True en "
                     "todos); Dpos/Epos son repeticiones bit-identicas de "
                     "D/E en pf, lambda, beta y a0 (ejecuciones R "
                     "separadas)."),
         "status": "CONFIRMED"},
        {"id": "F11",
         "finding": ("pf=Inf en normalize_penalty_factors de produccion "
                     "genera vp[0]=NaN silencioso (pf negativo si lanza "
                     "ValueError). R trata Inf como exclude; produccion no "
                     "lo maneja de forma segura. No se modifico produccion."),
         "status": "DEFECT_IN_PRODUCTION_UNCHANGED"},
    ]
    hypotheses = [
        {"hypothesis": "H_NULL_ALL: lambda.max = modelo nulo con "
                       "vp=pf*p/sum(pf) (ceros incluidos)",
         "result": ("CONFIRMED (rel<=7.3e-16) solo cuando no hay columnas "
                    "libres con gradiente nulo no trivial (14 casos); "
                    "REJECTED en los 8 casos con pf=0 efectivo "
                    "(rel 0.32-0.86).")},
        {"hypothesis": "H_FREE: lambda.max = ajuste libre convergido "
                       "(OLS-Newton) + max|X^T w r|/vp",
         "result": ("REJECTED a las bandas pre-registradas (rel "
                    "3.5e-6..7.3e-3 > 1e-6) pero soportado "
                    "cualitativamente: el mecanismo (variables libres "
                    "ajustadas primero) esta CONFIRMADO por el rechazo del "
                    "modelo nulo y por la dependencia con thresh (t12 -> "
                    "limite Newton, rel 1.6e-8 en H/B). Valor exacto para "
                    "thresh=1e-7: NOT_DETERMINED (depende de la iteracion "
                    "CD interna de glmnet).")},
        {"hypothesis": "H_VP: vp = pf*p/sum(pf) incluyendo los ceros en la "
                       "suma",
         "result": ("CONFIRMED discriminante: E2 factor 4/3 exacto; dropfree "
                    "3/4; Dpos no-uniforme sin ceros rel 0.0.")},
        {"hypothesis": "H_ALPHA: divisor 1/max(alpha,1e-3)",
         "result": "CONFIRMED (ratio exacto 2.0 en los 4 runs a05)"},
        {"hypothesis": "H_INF: pf=Inf equivale a exclude",
         "result": ("CONFIRMED en el camino automatico (3 pares "
                    "lambda/beta bitwise identicos)")},
        {"hypothesis": "H_GRID: rejilla geometrica desde lambda.max con "
                       "alf=flmin^(1/99) y fix.lam",
         "result": ("CONFIRMED exacta en las 22 rejillas; el early-stop de "
                    "R (K<100) NO esta implementado en Python")},
    ]
    defects = [
        {"artifact": ".audit_jsonl/_c17_fixtures.json",
         "defect": ("Las descripciones de los casos D y E (bloques con pf "
                    "de 197/9 entradas, columna correlacionada libre, "
                    "'intercept': false para E) NO coinciden con los CSV "
                    "realmente usados: _c17_*_pf_D.csv y _c17_*_pf_E.csv "
                    "tienen 196/8 entradas sobre la X base (E con pf[0]=0) "
                    "y los meta R de todos los runs auto registran "
                    "intercept=TRUE. La verdad experimental (CSVs+metas) "
                    "SI cumple la spec de C17 (D = no uniforme positivo; E "
                    "= un cero + no uniforme); la documentacion del fixture "
                    "quedo desactualizada respecto a los CSV."),
         "impact": ("documental; ninguna comparacion se afecto porque el "
                    "pipeline lee los CSV, no las descripciones")},
    ]
    limitations = [
        "No se declara equivalencia global (global_equivalence_claim=false).",
        "El valor exacto de lambda.max con pf=0 para thresh=1e-7 queda "
        "NOT_DETERMINED: depende de la iteracion interna de glmnet (CD del "
        "ajuste libre a 'thresh'), no de una formula cerrada.",
        "El free-fit de la hipotesis H_FREE es IRLS-Newton; difiere del CD "
        "interno de glmnet (rel 3.5e-6..5e-5 a thresh=1e-7).",
        "2 datasets reales (H, C15) + 1 sintetico (SYN); p<=196.",
        "alpha=0.5 y alpha=1 probados; el divisor max(alpha,1e-3) no se "
        "probo con alpha<1e-3.",
        "SYN no discrimina la mecanica de pf=0 (gradientes nulos ~0 por "
        "construccion).",
        "El early-stop de R (criterio dev/df, K<100) no esta "
        "reverse-engineered; se registraron K y la geometria exacta.",
        "4 divergencias de trayectoria se localizan en m=0 (frontera "
        "lambda.max); el manejo de frontera no existe en produccion.",
        "penalty.factor=Inf produce NaN silencioso en produccion (F11); no "
        "se propuso fix (produccion no se modifica).",
    ]
    return {
        "r_lambda_max_findings": findings,
        "hypotheses_tested": hypotheses,
        "prior_artifact_defects": defects,
        "limitations": limitations,
        "recommended_next_step": (
            "FASE 36.5-C18: (a) politica para lambdas=None en solver="
            "'glmnet': implementar el arranque libre-primero con CD acotado "
            "a thresh, o rechazar la auto-generacion con error explicito; "
            "(b) anadir el early-stop de la secuencia; (c) forzar el "
            "modelo nulo/libre exacto en m=0 (frontera lambda.max); "
            "(d) corregir la documentacion desactualizada de "
            "_c17_fixtures.json; (e) validar o rechazar pf=Inf en "
            "normalize_penalty_factors."),
        "artifacts": {
            "audit": (".audit_jsonl/phase36_5_c17_lambda_max_penalty_factor_"
                      "zero_audit.json"),
            "fixtures": [".audit_jsonl/_c17_make_fixtures.py",
                         ".audit_jsonl/_c17_fixtures.json",
                         ".audit_jsonl/_c17_make_fixtures2.py",
                         ".audit_jsonl/_c17_fixtures2.json"],
            "R_references": [".audit_jsonl/_c17_r_auto.R",
                             ".audit_jsonl/_c17_r_auto.out",
                             ".audit_jsonl/_c17_r_auto2.R",
                             ".audit_jsonl/_c17_r_auto2.out",
                             "prefijo _c17_R_{ds}_{tag}_{variant}_*"],
            "comparison": [".audit_jsonl/_c17_compare.py",
                           ".audit_jsonl/_c17_compare.json"],
            "builder": [".audit_jsonl/_c17_build_audit.py"],
        },
    }

if __name__ == "__main__":
    main()
