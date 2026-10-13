# C21-W informe final .audit_jsonl/phase36_5_c21_instrumented_glmnet.json
import hashlib, json, subprocess
from pathlib import Path
ROOT = Path(r"C:/Users/gomez/PyENMeval_V1.0"); O = ROOT/".audit_jsonl"
C21 = ROOT/"phase36_5_c21_src/glmnet-c21"
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""): h.update(c)
    return h.hexdigest().upper()
def run(c, t=120):
    try:
        r = subprocess.run(c, capture_output=True, text=True, timeout=t)
        return {"code": r.returncode, "out": (r.stdout or "")[:2000], "err": (r.stderr or "")[:800]}
    except Exception as e: return {"code": -1, "out": "", "err": repr(e)}

ver   = json.loads((O/"phase36_5_c21_verify_raw.json").read_text())
cmp1  = json.loads((O/"phase36_5_c21_full_compare_raw.json").read_text())
cmp2  = json.loads((O/"phase36_5_c21_thresh10_compare_raw.json").read_text())
ana   = json.loads((O/"phase36_5_c21_thresh10_analysis_raw.json").read_text())
mech  = json.loads((O/"phase36_5_c21_final_mech_raw.json").read_text())
setup = json.loads((O/"phase36_5_c21_setup_raw.json").read_text())
tool  = json.loads((O/"phase36_5_c21_toolchain_raw.json").read_text())

RS = r"C:/Program Files/R/R-4.4.2/bin/x64/Rscript.exe"
vers = run([RS, "-e",
  "cat(as.character(getRversion()),'|',as.character(packageVersion('glmnet')),'|',find.package('glmnet'))"])
libs = run([RS, "-e", "cat(paste(.libPaths(),collapse=';'))"])
NORMAL_DLL = Path("C:/Users/gomez/AppData/Local/R/win-library/4.4/glmnet/libs/x64/glmnet.dll")
INST_DLL = O/"phase36_5_c21_Rlib/glmnet/libs/x64/glmnet.dll"
prod_now = {f: sha(ROOT/f) for f in setup["prod"]}
ver["c21_hashes_extra"] = {
    "elnet_point_base_hpp": sha(C21/"src/glmnetpp/include/glmnetpp_bits/elnet_point/base.hpp")}

r = {}
r["phase"] = "36.5-C21"
r["title"] = ("Instrumentacion aislada de glmnet 4.1.10: coordinate descent interno y "
              "lambda_max con penalty.factor=0")
r["status"] = "EXECUTED"
r["state"] = "EVIDENCE_OBTAINED"
r["production_files_modified"] = False
r["global_equivalence_claim"] = False
r["no_destructive_ops"] = True
r["no_commits"] = True
r["objective"] = ("Determinar como calcula glmnet 4.1.10 lambda_max cuando penalty.factor=0, "
                  "cerrando las dos observaciones pendientes de C20: traza por pasada del CD y "
                  "valor exacto a thresh=1e-7.")

r["integrity_before"] = {
    "git_head": "011ddf65488f0297e7ffc480c2c9417a711363b1",
    "production_sha256": setup["prod"],
    "pristine_copy_root": ".audit_jsonl/phase36_5_c20_src/glmnet",
    "pristine_files": ver["pristine_manifest_n"],
    "normal_R_glmnet_DLL_sha256": ver["hashes"]["normal_R_glmnet_DLL"],
    "tarball": "https://cran.r-project.org/src/contrib/Archive/glmnet/glmnet_4.1-10.tar.gz",
    "tarball_sha256": ver["tarball_sha256"],
}
r["integrity_after"] = {
    "git_head": run(["git", "rev-parse", "HEAD"])["out"].strip(),
    "production_sha256": prod_now,
    "production_unchanged": all(prod_now[k] == setup["prod"][k] for k in prod_now),
    "pristine_copy_all_files_match_manifest": ver["pristine_all_ok"],
    "pristine_mismatch": ver["pristine_mismatch"],
    "normal_R_glmnet_DLL_sha256": sha(NORMAL_DLL),
    "normal_R_install_untouched": sha(NORMAL_DLL) == ver["hashes"]["normal_R_glmnet_DLL"],
    "c1_c20_artifacts_overwritten": False,
}
(O/"phase36_5_c21_report_part1.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
print("part1 ok; prod_unchanged=", r["integrity_after"]["production_unchanged"])
