# C22-F informe final (parte 2: formula, resultados 22 refs, pruebas, limites)
import hashlib, json
from pathlib import Path
ROOT = Path(r"C:/Users/gomez/PyENMeval_V1.0"); O = ROOT/".audit_jsonl"
r = json.loads((O/"phase36_5_c22_report_part1.json").read_text())
reg = json.loads((O/"phase36_5_c22_c_regression22.json").read_text())
foc = json.loads((O/"phase36_5_c22_d_part1.json").read_text())
nore = json.loads((O/"phase36_5_c22_d2_noregression.json").read_text())
rg = json.loads((O/"phase36_5_c22_d3_regress.json").read_text())
diag = json.loads((O/"phase36_5_c22_b_diagnosis.json").read_text())

r["diagnosis_before_edit"] = diag
r["formula_and_sequence_implemented"] = {
 "primitive_added": "compute_lambda_max_post_m0",
 "constant_added": "GLMNET_BIG_LAMBDA = 9.9e35",
 "sequence": [
  "1. w = wraw/sum(wraw)  (convencion existente del solver)",
  "2. pf crudos -> vp = pf*p/sum(pf) via normalize_penalty_factors (sin cambios)",
  "3. Xs = weighted_standardize(X, w, intr=intercept, isd=standardize).Xs  => matriz centrada por medias ponderadas (y escalada si standardize)",
  "4. paso m=0: GlmnetL1CD(...).fit(X, y, [9.9e35], sample_weight=w, penalty_factor=pf) — coordinate descent real, NO Newton",
  "5. g = compute_gradient(Xs, residual)  (residuo de ese estado)",
  "6. lambda_max = compute_lambda_max(g, vp, ju, alpha) = max_j |g_j|/vp_j / max(alpha,1e-3) sobre vp_j>0"],
 "unpenalised_handling": ("las columnas con vp<=0 (penalty.factor=0) se ajustan sin penalizacion en el paso m=0 "
   "y quedan EXCLUIDAS del maximo, igual que glmnet (initialize_point salta ju==0 y vp<=0)"),
 "newton_not_used": True,
 "tolerances_changed": False,
 "new_lambdas_None_route": False,
 "penalty_factor_Inf_still_rejected_or_unchanged": True,
 "maxnet_grid_untouched": True,
 "explicit_lambda_sequences_untouched": True,
}
r["results_before_after_per_case"] = {k: {
    "n": v["n"], "p": v["p"], "flmin": v["flmin"], "K_R": v["K_R"],
    "n_free_pf0": v["n_free_pf0"], "R_lambda1": v["R_lambda1"],
    "before_rel": v["before"]["rel"], "before_class": v["before"]["class"],
    "after_rel": v["after"]["rel"], "after_class": v["after"]["class"],
    "m0_passes": v["m0_passes"], "seq_max_rel_before": v["before"]["seq_max_rel"],
    "seq_max_rel_after": v["after"]["seq_max_rel"],
    "first_div_m_before": v["before"]["first_div_m"],
    "first_div_m_after": v["after"]["first_div_m"]}
  for k, v in reg["per_case"].items()}
r["r_references_22"] = {
 "reference": "22 _c17_R_<ds>_<tag>_auto_{lambda,beta,a0}.csv (reales, glmnet 4.1.10)",
 "comparators_and_hashes": "identicos a los de C17 (_c17_compare.py: compute_lambda_max + make_lambda_sequence, tol MATCH<=1e-12, NRD<=1e-6)",
 "n_refs": reg["n_refs"],
 "counts_before": reg["counts"]["before"],
 "counts_after": reg["counts"]["after"],
 "divergent_before": reg["divergent_before"],
 "divergent_after": reg["divergent_after"],
 "eight_lambda_max_divergences_at_m0_resolved": len(reg["divergent_before"]) == 8 and len(reg["divergent_after"]) == 0,
 "full_sequence_verified_not_just_lambda_max": True,
 "sequence_max_rel_after": max(v["after"]["seq_max_rel"] for v in reg["per_case"].values()),
 "previously_matching_preserved": all(
     v["after"]["rel"] <= max(v["before"]["rel"], 0.0) + 1e-15 for v in reg["per_case"].values()),
 "regressions": reg["regressions"],
 "classification_counts_after_by_case": {k: v["final_class"] for k, v in reg["per_case"].items()},
}
r["focused_tests"] = foc["focused"]
r["explicit_lambda_regression"] = rg["explicit_lambda"]
r["maxnet_grid_regression"] = rg["maxnet_grid"]
r["guards"] = rg["guards"]
r["no_regression_proof"] = {
 "method": "el modulo PRE-EDIT (backup) y el POST-EDIT se cargan como modulos independientes y se comparan",
 "identical": nore["pre_edit_vs_post_edit_identical"],
 "per_case": nore["per_case"],
 "note": ("beta, a0, npasses y convergencia son BITWISE iguales pre vs post en los 3 casos. "
   "Las primitivas no tocadas (null_state, normalize_penalty_factors, compute_lambda_max, "
   "make_lambda_sequence) tambien son bitwise iguales."),
}
(O/"phase36_5_c22_report_part2.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
print("part2 ok; keys=", len(r))
print("after counts=", r["r_references_22"]["counts_after"])
print("8 resolved=", r["r_references_22"]["eight_lambda_max_divergences_at_m0_resolved"])
print("identical=", nore["pre_edit_vs_post_edit_identical"])
