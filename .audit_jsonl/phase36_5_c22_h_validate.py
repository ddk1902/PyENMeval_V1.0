# C22-H validacion posterior del informe: relectura + cruce con salidas reales
import hashlib, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(r"C:/Users/gomez/PyENMeval_V1.0"); O = ROOT/".audit_jsonl"
F = ROOT/"tests/fixtures/phase36_4"
sys.path.insert(0, str(ROOT))
from pyenmeval import _glmnet_l1_cd as M
P = O/"phase36_5_c22_lambda_max_correction.json"
raw = P.read_text(encoding="utf-8")
d = json.loads(raw)
checks = []
def ck(n, c): checks.append((n, bool(c)))

ck("json_parses", True)
ck("state_allowed", d["state"] in {"CORRECTED_AND_VALIDATED","CORRECTED_WITH_LIMITATIONS","DIAGNOSED_NOT_CORRECTED","BLOCKED"})
ck("global_equivalence_claim_false", d["global_equivalence_claim"] is False)
ck("no_commits", d["no_commits"] is True)
ck("no_destructive_git", d["no_destructive_git_ops"] is True)
ck("c1_c21_not_overwritten", d["c1_c21_artifacts_overwritten"] is False)
ck("head_unchanged", d["integrity_before"]["git_head"] == d["integrity_after"]["git_head"] == "011ddf65488f0297e7ffc480c2c9417a711363b1")
ck("only_one_prod_file_modified", d["integrity_after"]["files_modified"] == ["pyenmeval/_glmnet_l1_cd.py"])
ck("ten_files_unchanged_bitwise", d["integrity_after"]["n_files_unchanged"] == 10 and d["integrity_after"]["unchanged_bitwise_identical_to_c21"])
ck("has_11_hashes_after", len(d["integrity_after"]["production_sha256"]) == 11)
ck("backup_matches_pre_edit", d["backup_matches_pre_edit"] is True)
ck("diff_removed_docstring_only", len(d["diff_stats"]["removed_lines_docstring_only"]) == 2)
ck("has_formula", len(d["formula_and_sequence_implemented"]["sequence"]) == 6)
ck("newton_not_used", d["formula_and_sequence_implemented"]["newton_not_used"] is True)
ck("no_new_lambdas_None_route", d["formula_and_sequence_implemented"]["new_lambdas_None_route"] is False)
ck("tolerances_unchanged", d["formula_and_sequence_implemented"]["tolerances_changed"] is False)
ck("22_refs_present", d["r_references_22"]["n_refs"] == 22)
ck("22_cases_reported", len(d["results_before_after_per_case"]) == 22)
ck("8_divergences_resolved", d["r_references_22"]["eight_lambda_max_divergences_at_m0_resolved"] is True)
ck("zero_regressions", d["r_references_22"]["regressions"] == [])
ck("all_22_match_after", set(d["r_references_22"]["counts_after"].keys()) == {"MATCH"} and d["r_references_22"]["counts_after"]["MATCH"] == 22)
ck("full_sequence_verified", d["r_references_22"]["full_sequence_verified_not_just_lambda_max"] is True)
ck("no_regression_bitwise", d["no_regression_proof"]["identical"] is True)
ck("explicit_lambda_bitwise", all(v["lambda_bitwise_vs_input_grid"] for v in d["explicit_lambda_regression"].values()))
ck("maxnet_max_rel_zero", d["maxnet_grid_regression"]["max_rel_vs_primitive"] == 0.0)
ck("has_failed_test_documented", len(d["tests"]["failed"]) == 1)
ck("pre_existing_failure_labelled", "PRE-EXISTING" in d["tests"]["failed"][0]["verdict"])
ck("has_limitations", len(d["limitations_and_pending_discrepancies"]) >= 6)
ck("state_not_CORRECTED_AND_VALIDATED_because_of_L2", d["state"] == "CORRECTED_WITH_LIMITATIONS")

# ---- cruce con salidas REALES reejecutadas ahora ----
def lv(p): return np.atleast_1d(np.loadtxt(p, delimiter=","))
def load(p, ndmin=2): return np.loadtxt(p, delimiter=",", ndmin=ndmin)
recomputed = {}
for ds, tg in [("H","B"), ("H","C"), ("C15","E")]:
    if ds == "H":
        X = load(F/"H_mm.csv"); y = lv(F/"H_p.csv"); w = lv(F/"H_w.csv")
    else:
        X = load(O/"_c15_X.csv"); y = lv(O/"_c15_y.csv"); w = lv(O/"_c15_w.csv")
    pf = lv(O/f"_c17_{ds}_pf_{tg}.csv")
    lm, _ = M.compute_lambda_max_post_m0(X, y, sample_weight=w, penalty_factor=pf)
    recomputed[f"{ds}/{tg}"] = float(lm)
for k, v in recomputed.items():
    ck(f"live_lambda_max_matches_report::{k}",
       v == d["results_before_after_per_case"][k]["after_rel"] * 0 + d["focused_tests"][k]["lambda_max"])
# spot-check de las 22 referencias contra R (recalculo en vivo)
bad22 = []
for key, v in d["results_before_after_per_case"].items():
    ds, tg = key.split("/")
    if ds == "H":
        X = load(F/"H_mm.csv"); y = lv(F/"H_p.csv"); w = lv(F/"H_w.csv")
    elif ds == "C15":
        X = load(O/"_c15_X.csv"); y = lv(O/"_c15_y.csv"); w = lv(O/"_c15_w.csv")
    else:
        X = load(O/"_c17_SYN_X.csv"); y = lv(O/"_c17_SYN_y.csv"); w = lv(O/"_c17_SYN_w.csv")
    pf = lv(O/f"_c17_{ds}_pf_{tg}.csv")
    lm, _ = M.compute_lambda_max_post_m0(X, y, sample_weight=w, penalty_factor=pf)
    if abs(lm - v["R_lambda1"])/abs(v["R_lambda1"]) > 1e-6:
        bad22.append(key)
ck("all_22_live_recompute_within_1e-6_of_R", len(bad22) == 0)

failed = [n for n, ok in checks if not ok]
out = {"file": ".audit_jsonl/phase36_5_c22_lambda_max_correction.json",
       "bytes": len(raw.encode("utf-8")),
       "sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest().upper(),
       "n_checks": len(checks), "n_failed": len(failed), "failed": failed,
       "all_passed": len(failed) == 0,
       "live_recomputed_lambda_max": recomputed,
       "live_bad_22": bad22}
(O/"phase36_5_c22_report_validation.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
