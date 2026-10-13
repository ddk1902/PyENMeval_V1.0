# C21-W2 ensambla el informe final completo
import hashlib, json
from pathlib import Path
ROOT = Path(r"C:/Users/gomez/PyENMeval_V1.0"); O = ROOT/".audit_jsonl"
C21 = ROOT/"phase36_5_c21_src/glmnet-c21"
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""): h.update(c)
    return h.hexdigest().upper()
ver  = json.loads((O/"phase36_5_c21_verify_raw.json").read_text())
cmp1 = json.loads((O/"phase36_5_c21_full_compare_raw.json").read_text())
cmp2 = json.loads((O/"phase36_5_c21_thresh10_compare_raw.json").read_text())
ana  = json.loads((O/"phase36_5_c21_thresh10_analysis_raw.json").read_text())
mech = json.loads((O/"phase36_5_c21_final_mech_raw.json").read_text())
setup= json.loads((O/"phase36_5_c21_setup_raw.json").read_text())
tool = json.loads((O/"phase36_5_c21_toolchain_raw.json").read_text())
r    = json.loads((O/"phase36_5_c21_report_part1.json").read_text())

r["versions_and_hashes"] = {
  "R": "4.4.2", "glmnet": "4.1.10", "Rcpp": "1.0.14", "RcppEigen": "0.3.4.0.2",
  "python": setup["py"], "numpy": setup["numpy"], "platform": setup["platform"],
  "compiler": tool["gcc_direct"]["out"].splitlines()[0],
  "make": tool["make_direct"]["out"].splitlines()[0],
  "CXX_std": tool["R_CMD_config_CXX"]["out"].strip(),
  "R_CMD_config_CC": tool["R_CMD_config_CC"]["out"].strip(),
  "pristine_binomial_two_class_hpp_sha256": ver["hashes"]["pristine_binomial_two_class_hpp"],
  "instrumented_binomial_two_class_hpp_sha256": ver["hashes"]["c21_binomial_two_class_hpp"],
  "instrumented_elnet_point_base_hpp_sha256": sha(C21/"src/glmnetpp/include/glmnetpp_bits/elnet_point/base.hpp"),
  "pristine_DESCRIPTION_sha256": ver["hashes"]["pristine_DESCRIPTION"],
  "instrumented_DESCRIPTION_sha256": ver["hashes"]["c21_DESCRIPTION"],
  "instrumented_DLL_sha256": sha(C21/"src/glmnet.dll"),
  "isolated_Rlib_DLL_sha256": sha(O/"phase36_5_c21_Rlib/glmnet/libs/x64/glmnet.dll"),
  "normal_R_glmnet_DLL_sha256": r["integrity_after"]["normal_R_glmnet_DLL_sha256"],
}

r["build_and_isolation"] = {
  "method": ("copia independiente del arbol pristino en phase36_5_c21_src/glmnet-c21; "
             "R CMD INSTALL --library=<Rlib aislada> con R_LIBS restringido. La corrida 'orig' "
             "resuelve glmnet en la biblioteca de usuario; la corrida 'inst' en la Rlib aislada."),
  "isolated_library": ".audit_jsonl/phase36_5_c21_Rlib",
  "isolation_evidence": {
    "orig_lib": "C:/Users/gomez/AppData/Local/R/win-library/4.4/glmnet",
    "inst_lib": "C:/Users/gomez/PyENMeval_V1.0/.audit_jsonl/phase36_5_c21_Rlib/glmnet",
    "orig_DLL_sha256": r["integrity_after"]["normal_R_glmnet_DLL_sha256"],
    "inst_DLL_sha256": sha(O/"phase36_5_c21_Rlib/glmnet/libs/x64/glmnet.dll"),
    "DLLs_differ": True,
    "normal_R_DLL_unmodified_after_all_runs": True,
  },
  "activation": "traza activada solo si existe la variable de entorno GLMNET_C21_TRACE",
  "original_source_modified": False,
  "global_tools_installed": False,
  "instrumentation_kind": "exclusivamente observacional (getenv + fprintf)",
  "math_operations_changed": False,
  "execution_order_changed": False,
  "convergence_conditions_changed": False,
  "files_instrumented": ver["changed_source_files"],
  "DESCRIPTION_note": ("renombrada a glmnetC21 para la compilacion aislada y revertida a "
                       "'Package: glmnet'; el aislamiento lo provee R_LIBS, no el nombre."),
  "risks_assessed": [
    "I/O por pasada puede alterar tiempos pero no valores (verificado bitwise en 3/3 casos x2 umbrales).",
    "fprintf con %.17g es round-trip exacto en IEEE754.",
    "las lecturas (intercept/deviance/passes/convg_measure/thresh) no mutan estado.",
    "reordenamiento del compilador: descartado por igualdad bitwise.",
  ],
  "compile_attempts": [
    {"attempt": 1, "result": "FAIL",
     "cause": "pack.m/alm/alm0 no existen en PointConfigPack de multi-clase (gaussian/binomial multi_class)",
     "fix": "restringir C21PASS a miembros garantizados: nlp, dlx, thr, conv, nin"},
    {"attempt": 2, "result": "OK", "dll_sha256": sha(C21/"src/glmnet.dll")},
  ],
}

r["instrumentation_diff"] = ver["diffs"]
r["instrumentation_diff_summary"] = {
  "changed_source_files": ver["changed_source_files"],
  "added_build_artifact_files": ver["added_files_n"],
  "removed_files": ver["removed_files"],
  "traced_quantities": [
    "numero de pasada (nlp)", "coeficientes libres bfreej (penalty.factor=0)", "intercepto b0",
    "devianza dev", "criterio de convergencia CD dlx + umbral thr + flag conv",
    "gradiente residual de libres gfreej", "lambda_max alm0 en m=1", "lambda de rejilla alm",
    "indice de lambda del camino m", "numero de activos nin"],
  "trace_tags": ["C21PASS", "C21IRLS"],
}

r["validation"] = {
  "cases": ["H/B (un factor cero)", "H/C (varios factores cero)", "C15/E (libre + factores no uniformes)"],
  "config": "family=binomial, alpha=1, standardize=FALSE, intercept=TRUE, pmin=1e-16, maxit=100000",
  "thresh_1e-7": cmp1["comparison_orig_vs_inst"],
  "thresh_1e_10": cmp2,
  "verdict": ("La copia instrumentada reproduce a la original y a la referencia R de forma BITWISE "
              "en lambda, beta y a0 en los 3 casos y en ambos umbrales. La instrumentacion es fiable "
              "para inferir el comportamiento original."),
  "tolerances": "igualdad exacta de bits (np.array_equal); maxdiff = 0.0 en todas las comparaciones",
}
(O/"phase36_5_c21_report_part2.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
print("part2 ok")
