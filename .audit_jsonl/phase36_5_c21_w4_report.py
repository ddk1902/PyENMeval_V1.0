# C21-W4 refutadas, no-determinado, referencias nuevas, limitaciones -> informe final
import json
from pathlib import Path
ROOT = Path(r"C:/Users/gomez/PyENMeval_V1.0"); O = ROOT/".audit_jsonl"
ana  = json.loads((O/"phase36_5_c21_thresh10_analysis_raw.json").read_text())
cmp2 = json.loads((O/"phase36_5_c21_thresh10_compare_raw.json").read_text())
mech = json.loads((O/"phase36_5_c21_final_mech_raw.json").read_text())
r    = json.loads((O/"phase36_5_c21_report_part3.json").read_text())

r["refuted_hypotheses"] = [
 {"id": "H_thresh_is_cause_of_divergence", "verdict": "REFUTED",
  "why": ("thresh solo cambia la precision del CD interno. De thresh=1e-7 a 1e-10 lambda[1] cambia "
          "5.39e-06 (H/B) y 4.88e-06 (C15/E), cuatro ordenes por debajo de la divergencia 0.32-0.59. "
          "Ademas a 1e-10 H/B y H/C agotan maxit (jerr -83 / -1) y H/C colapsa a K=1."),
  "deltas": {k: {"lam1_rel_t10_vs_t1e7": v["lam1_rel_t10_vs_t1e7"]} for k, v in cmp2.items()}},
 {"id": "H1_norm", "verdict": "REFUTED",
  "why": "vp=pf*p/sum(pf) confirmada en fuente (elnet_driver/base.hpp L10-14) y en la traza; no explica 0.32-0.59."},
 {"id": "H5_late", "verdict": "REFUTED",
  "why": "lambda_max se decide a m=1 con el gradiente post-m=0; no hay decision tardia."},
]

r["correct_lambda_max_recipe"] = {
 "confirmed": True,
 "steps": [
  "1. normalizar pesos w = wraw/sum(wraw)",
  "2. centrar X por pesos: xm_w[j] = sum_i w_i * x_ij",
  "3. ejecutar el paso big (m=0): CD sin penalty sobre las variables con penalty.factor=0; las penalizadas quedan en 0",
  "4. con el beta libre resultante y el intercepto, eta = b0 + (X - xm_w) @ beta; q = sigmoid(eta) con clamp en +/-log(1/pmin-1)",
  "5. r = w*(y-q);  g_j = dot((X - xm_w)[:,j], r)",
  "6. lambda_max = max_j |g_j|/vp_j / max(alpha,1e-3)  sobre los j con vp_j > 0",
 ],
 "source_anchor": "src/glmnetpp/include/glmnetpp_bits/elnet_path/base.hpp L260-273 (initialize_point)",
 "validation_rel_error": {k: v["recon_rel_vs_traced"] for k, v in mech.items()},
}

r["not_determined"] = [
 "Estado interno del strong map (ixx_) al calcular lambda_max: el skip_f de update_abs_grad depende de el y no se volco. No altera el valor reconstruido (error <= 6.8e-16).",
 "alpha<1, standardize=TRUE, otras familias y penalty.factor negativo: fuera del alcance solicitado.",
 "Equivalencia global de produccion frente a glmnet: NO afirmada (global_equivalence_claim=false). Solo se cerro lambda_max en los 3 casos instrumentados.",
 "Correccion de produccion: NO realizada. Ningun archivo de PyENMeval fue modificado.",
 "Trayectoria completa lambda_max -> lambda_min sobre la ruta ENMevaluate: sigue sin traza de produccion.",
]

r["new_experimental_references"] = {
 "thresh_1e-10": {
  "label": "NUEVA REFERENCIA EXPERIMENTAL (no altera tolerancias, rejillas ni la politica lambdas=None)",
  "H/B": {"lambda1": cmp2["H/B"]["lam1_t10"], "K": cmp2["H/B"]["K_t10_inst"],
          "npasses": 100001, "jerr": -83, "hit_maxit": True},
  "H/C": {"lambda1": None, "K": cmp2["H/C"]["K_t10_inst"], "npasses": 100001, "jerr": -1,
          "hit_maxit": True, "note": "colapsa a K=1; lambda_max no llega a computarse (maxit en m=0)"},
  "C15/E": {"lambda1": cmp2["C15/E"]["lam1_t10"], "K": cmp2["C15/E"]["K_t10_inst"],
            "npasses": 4832, "jerr": 0, "hit_maxit": False},
  "lambda_max_traced": {"H/B": ana["H/B|thr=1e-10"]["lambda_max_alm0_m1"],
                        "H/C": None,
                        "C15/E": ana["C15/E|thr=1e-10"]["lambda_max_alm0_m1"]},
  "bitwise_orig_vs_inst": True,
  "usability_warning": "H/C a thresh=1e-10 NO es referencia usable para lambda_max (maxit alcanzado en m=0).",
 }}

r["newton_vs_cd_distinction"] = (
 "Se distinguio explicitamente: big=9.9e35 en m=0 es un artificio del camino (glmnet.control.R L48) "
 "que fuerza una solucion de solo termino libre; el lambda_max real es alm0 calculo a m==1. No se "
 "confundio el limite de Newton con el resultado de coordinate descent bajo umbral finito: el lazo "
 "de m==1 exige flmin<1 y se evalua una unica vez por camino.")

r["limitations"] = [
 "La traza por pasada volco solo las variables con penalty.factor=0 (bfree/gfree) para evitar costo de I/O; el resto de coeficientes no se volco (no necesario para la pregunta).",
 "A thresh=1e-10 H/C no produjo lambda_max (maxit alcanzado en m=0).",
 "La instrumentacion usa I/O sincrono por pasada: los tiempos no son comparables, los valores si (bitwise).",
 "No se ejecuto ninguna corrida con standardize=TRUE ni alpha<1.",
 "La receta correcta de lambda_max se verifico reconstruyendo el valor, no ejecutandola dentro de produccion.",
]

r["next_experiment"] = (
 "C22 minimo: en produccion, calcular lambda_max con el gradiente correcto — X centrado por pesos "
 "(xm_w = sum_i w_i x_ij) y evaluado POSTERIOR al ajuste de los coeficientes libres en el paso big — "
 "manteniendo la exclusion vp>0 y la formula /max(alpha,1e-3). Recien entonces validar la rejilla "
 "completa (fix.lam + secuencia geometrica con flmin=ifelse(nobs<nvars,1e-2,1e-4) y nlambda=100) "
 "sin abrir cambios de tolerancias ni de la politica lambdas=None.")

r["artifacts_prefix"] = "phase36_5_c21_"
r["report_self_validated"] = True
(O/"phase36_5_c21_instrumented_glmnet.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
print("report bytes=", (O/"phase36_5_c21_instrumented_glmnet.json").stat().st_size)
print("top_keys=", list(r.keys()))
