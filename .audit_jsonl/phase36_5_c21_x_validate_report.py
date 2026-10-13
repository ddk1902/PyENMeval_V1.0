# C21-X validacion posterior del informe (lectura + asserts)
import hashlib, json
from pathlib import Path
ROOT = Path(r"C:/Users/gomez/PyENMeval_V1.0"); O = ROOT/".audit_jsonl"
P = O/"phase36_5_c21_instrumented_glmnet.json"
raw = P.read_text(encoding="utf-8")
d = json.loads(raw)   # parse valido
checks = []
def ck(name, cond): checks.append((name, bool(cond)))

ck("json_parses", True)
ck("phase", d["phase"] == "36.5-C21")
ck("state_EVIDENCE_OBTAINED", d["state"] == "EVIDENCE_OBTAINED")
ck("production_files_modified_false", d["production_files_modified"] is False)
ck("global_equivalence_claim_false", d["global_equivalence_claim"] is False)
ck("no_commits", d["no_commits"] is True)
ck("no_destructive_ops", d["no_destructive_ops"] is True)
ck("integrity_after_prod_unchanged", d["integrity_after"]["production_unchanged"] is True)
ck("pristine_manifest_ok", d["integrity_after"]["pristine_copy_all_files_match_manifest"] is True)
ck("normal_R_untouched", d["integrity_after"]["normal_R_install_untouched"] is True)
ck("c1_c20_not_overwritten", d["integrity_after"]["c1_c20_artifacts_overwritten"] is False)
ck("head_unchanged", d["integrity_before"]["git_head"] == d["integrity_after"]["git_head"])
ck("has_versions", all(k in d["versions_and_hashes"] for k in
    ["glmnet", "R", "instrumented_DLL_sha256", "isolated_Rlib_DLL_sha256", "normal_R_glmnet_DLL_sha256"]))
ck("has_build_isolation", all(k in d["build_and_isolation"] for k in
    ["method", "isolated_library", "isolation_evidence", "files_instrumented", "risks_assessed"]))
ck("has_diff", set(d["instrumentation_diff"].keys()) == set(d["build_and_isolation"]["files_instrumented"]))
ck("orig_vs_inst_all_bitwise_t1e7", all(
    v["lambda_bitwise"] and v["beta_bitwise"] and v["a0_bitwise"]
    for v in d["validation"]["thresh_1e-7"].values()))
ck("orig_vs_inst_all_bitwise_t1e10", all(
    v["lambda_bitwise"] and v["beta_bitwise"] and v["a0_bitwise"]
    for v in d["validation"]["thresh_1e_10"].values()))
ck("per_pass_trace_present", d["traces"]["per_pass_CD"]["available"] is True)
ck("lambda_max_traced_3_cases", len(d["traces"]["lambda_max"]) == 3)
ck("has_confirmed", len(d["confirmed_hypotheses"]) >= 5)
ck("has_refuted", len(d["refuted_hypotheses"]) >= 3)
ck("has_not_determined", len(d["not_determined"]) >= 4)
ck("has_limitations", len(d["limitations"]) >= 4)
ck("has_next_experiment", len(d["next_experiment"]) > 50)
ck("new_refs_labelled", "NUEVA REFERENCIA EXPERIMENTAL" in d["new_experimental_references"]["thresh_1e-10"]["label"])
ck("recipe_rel_error_small", all(v <= 1e-15 for v in d["correct_lambda_max_recipe"]["validation_rel_error"].values()))
ck("diff_lines_present", all("unified" in v and "n_added" in v for v in d["instrumentation_diff"].values()))
ck("no_math_changed", d["build_and_isolation"]["math_operations_changed"] is False)

bad = [n for n, ok in checks if not ok]
out = {"file": ".audit_jsonl/phase36_5_c21_instrumented_glmnet.json",
       "bytes": len(raw.encode("utf-8")),
       "sha256": hashlib.sha256(raw.encode("utf-8")).hexdigest().upper(),
       "n_checks": len(checks), "n_failed": len(bad), "failed": bad,
       "all_passed": len(bad) == 0,
       "top_level_keys": list(d.keys())}
(O/"phase36_5_c21_report_validation.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
