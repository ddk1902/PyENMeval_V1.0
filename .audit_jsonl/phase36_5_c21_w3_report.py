# C21-W3 trazas + hipotesis -> informe final (parte A)
import json
from pathlib import Path
ROOT = Path(r"C:/Users/gomez/PyENMeval_V1.0"); O = ROOT/".audit_jsonl"
ana  = json.loads((O/"phase36_5_c21_thresh10_analysis_raw.json").read_text())
mech = json.loads((O/"phase36_5_c21_final_mech_raw.json").read_text())
r    = json.loads((O/"phase36_5_c21_report_part2.json").read_text())

r["traces"] = {
  "per_pass_CD": {
    "available": True,
    "note": "C20 dejo esto BLOCKED (sin acceso al CD interno sin recompilar); aqui se obtuvo por recompilacion aislada.",
    "thresh_1e-7": {k: {
        "n_cd_passes": v["n_cd_passes"], "n_irls_cycles": v["n_irls"],
        "m0_alm": v["m0_alm"], "m0_alm0": v["m0_alm0"], "m0_cd_passes": v["m0_cd_passes"],
        "m0_dev_first": v["m0_dev_first"], "m0_dev_last": v["m0_dev_last"],
        "m0_b0_first": v["m0_b0_first"], "m0_b0_last": v["m0_b0_last"],
        "m0_free_last": v["m0_free_last"], "m0_first_pass": v.get("m0_first_pass"),
        "m0_last_pass": v.get("m0_last_pass"), "m0_n_converged": v.get("m0_n_converged"),
      } for k, v in ana.items() if v["thr"] == 1e-7},
    "thresh_1e-10": {k: {
        "n_cd_passes": v["n_cd_passes"], "n_irls_cycles": v["n_irls"],
        "m0_cd_passes": v["m0_cd_passes"], "m0_b0_first": v["m0_b0_first"],
        "m0_b0_last": v["m0_b0_last"], "m0_free_last": v["m0_free_last"],
        "m0_first_pass": v.get("m0_first_pass"), "m0_last_pass": v.get("m0_last_pass"),
        "hit_maxit": v.get("jerr_proxy_maxit"),
      } for k, v in ana.items() if v["thr"] == 1e-10},
  },
  "lambda_max": {k: {
      "alm0_at_m1_traced": v["lambda_max_alm0_m1"], "alm_at_m1_grid1": v["grid1_alm_m1"],
      "alf": v.get("alf"), "R_lambda1_reported": v["R_lambda1"],
      "fixlam_reconstruction": v.get("fixlam_recon"), "fixlam_rel_vs_R": v.get("fixlam_rel_vs_R"),
      "lmax_rel_vs_R_lambda1": v.get("lmax_rel_vs_R_lambda1"),
    } for k, v in ana.items() if v["thr"] == 1e-7},
  "trace_files": [".audit_jsonl/phase36_5_c21_trace_HB_inst.txt",
                  ".audit_jsonl/phase36_5_c21_trace_HC_inst.txt",
                  ".audit_jsonl/phase36_5_c21_trace_C15E_inst.txt",
                  ".audit_jsonl/phase36_5_c21_trace_HB_inst_t10.txt",
                  ".audit_jsonl/phase36_5_c21_trace_HC_inst_t10.txt",
                  ".audit_jsonl/phase36_5_c21_trace_C15E_inst_t10.txt"],
}

r["confirmed_hypotheses"] = [
 {"id": "H2_free", "verdict": "CONFIRMED",
  "evidence": ("a m=0 glmnet fija alm=big=9.9e35 y ejecuta CD libre: los coeficientes con vp=0 se "
               "ajustan sin shrinkage (traza H/B bfree0 2.518 -> 3.6555; H/C free0/free1 hasta "
               "-12.396/+15.748) mientras los penalizados permanecen en 0."),
  "m0_cd_passes": {"H/B": 30, "H/C": 4276, "C15/E": 13}},
 {"id": "H3_grad", "verdict": "CONFIRMED_AND_QUANTIFIED",
  "evidence": ("lambda_max se calcula en initialize_point SOLO a m==1, con el gradiente abs_grad() "
               "POSTERIOR al paso m=0 (no el gradiente nulo), evaluado sobre X centrado por pesos. "
               "La reconstruccion max_j |g_j|/vp_j reproduce el valor trazado con error relativo "
               "<= 6.8e-16 en los 3 casos."),
  "reconstruction_rel_error": {k: v["recon_rel_vs_traced"] for k, v in mech.items()}},
 {"id": "H_exclusion_free", "verdict": "CONFIRMED",
  "evidence": ("el lazo de lambda_max salta ju==0 y vp<=0 (elnet_path/base.hpp L267-270): las "
               "variables con penalty.factor=0 NO participan en el maximo. Produccion ya las "
               "excluye (mask vp>0), asi que la exclusion NO es la causa de la divergencia.")},
 {"id": "H_lambda_max_exact_value", "verdict": "CONFIRMED",
  "evidence": ("valor exacto a thresh=1e-7: H/B 0.00040703428587530245, H/C 0.00040415815369889904, "
               "C15/E 0.12735568363879213. Coinciden con lambda[1] de R (rel <= 9.4e-16). "
               "Nota: lambda[0] de R es su extrapolacion fix.lam, no lambda_max."),
  "values_thresh_1e-7": {k: v["lambda_max_glmnet_traced"] for k, v in mech.items()}},
 {"id": "H_fixlam", "verdict": "CONFIRMED_EXACT",
  "evidence": ("lambda[0] de R = fix.lam = exp(2*log(alm_m1) - log(alm_m1*alf)); reproduce R con "
               "error relativo 0.0 (bitwise) en los 3 casos."),
  "alf": {k: mech[k]["alf"] for k in mech},
  "flmin_inferred": {"H": 0.01, "C15": 0.0001},
  "flmin_note": ("flmin=1e-2 en H (nobs<nvars) y 1e-4 en C15 (nobs>nvars), acorde con el default "
                 "lambda.min.ratio=ifelse(nobs<nvars,1e-2,1e-4); nlambda=100.")},
 {"id": "ROOT_CAUSE_production", "verdict": "CONFIRMED",
  "evidence": ("La divergencia de produccion NO proviene de penalty.factor=0 ni de la exclusion de "
               "libres, sino de que produccion evalua lambda_max con el gradiente NULO (modelo de "
               "solo intercepto) sobre X sin centrar, mientras glmnet usa el gradiente posterior a "
               "m=0 sobre X centrado por pesos. Con el gradiente correcto el error baja de 0.32-0.59 "
               "a <= 6.8e-16."),
  "production_rel_error": {k: v["production_rel_vs_R"] for k, v in mech.items()},
  "corrected_rel_error": {k: v["recon_rel_vs_R"] for k, v in mech.items()},
  "reproduces_c17_c20_divergence": True},
]
(O/"phase36_5_c21_report_part3.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
print("part3 ok")
