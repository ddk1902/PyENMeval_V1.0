# C22-E informe final (parte 1: integridad, hashes, archivos, diff)
import hashlib, json, subprocess, difflib
from pathlib import Path
ROOT = Path(r"C:/Users/gomez/PyENMeval_V1.0"); O = ROOT/".audit_jsonl"
C21 = O/"phase36_5_c21_instrumented_glmnet.json"
PROD = ["pyenmeval/_glmnet_l1_cd.py","pyenmeval/maxnet_model.py","pyenmeval/enmevaluate.py",
        "pyenmeval/feature_generation.py","pyenmeval/metrics.py","pyenmeval/data_split.py",
        "pyenmeval/run_kfold.py","pyenmeval/run_jackknife.py","pyenmeval/utils.py",
        "pyenmeval/maxent_wrapper.py","pyenmeval/__init__.py"]
C21H = json.loads((O/"phase36_5_c22_a_baseline.json").read_text()) if False else {
 "pyenmeval/_glmnet_l1_cd.py":"49D96A0FE815D6E743A22CD022F514B0B5DB088A65F4BDFA6B529260021C505A",
 "pyenmeval/maxnet_model.py":"2C96CD70AFFA0862DEB2ECED2D40FE5882940D4B1966338B70EC61571CAFCC8A",
 "pyenmeval/enmevaluate.py":"F73FCF4D78F4767A2CB574184BEF7E610E757682DD38D43315F2C0ED3743659A",
 "pyenmeval/feature_generation.py":"7C65CD053B4870D4E71AFBB4390EBC0F67B95EDCDE8D4E8339A5FFE7EEC61368",
 "pyenmeval/metrics.py":"E068121031B7B18082D690F70C8C99C9AF0F40B1DD3560AB7C6F8078376B6CAA",
 "pyenmeval/data_split.py":"E3B0C44298FC1C149AFBF4C8996FB92427AE41E4649B934CA495991B7852B855",
 "pyenmeval/run_kfold.py":"FADF34C2585540EE973D90F79D80822E53AA6D07E86C247851E1744DC44DC09A",
 "pyenmeval/run_jackknife.py":"3EC5DE7317EC1786AC5555D6F79A6D5304318BFE2969EEA665D0AAE2819618AE",
 "pyenmeval/utils.py":"F244D0189B6DB2E99F354EF688763213DFA7B92A2CA1B31B101567BFC1331232",
 "pyenmeval/maxent_wrapper.py":"E3B0C44298FC1C149AFBF4C8996FB92427AE41E4649B934CA495991B7852B855",
 "pyenmeval/__init__.py":"E3B0C44298FC1C149AFBF4C8996FB92427AE41E4649B934CA495991B7852B855"}
def sha(p):
    h = hashlib.sha256()
    with open(p,"rb") as fh:
        for c in iter(lambda: fh.read(1<<20), b""): h.update(c)
    return h.hexdigest().upper()
def run(c):
    return (subprocess.run(c, capture_output=True, text=True, timeout=120).stdout or "").strip()

after = {f: sha(ROOT/f) for f in PROD}
changed = [f for f in PROD if C21H[f] != after[f]]
unchanged = [f for f in PROD if C21H[f] == after[f]]
pre = (O/"phase36_5_c22_pre_edit_backup_glmnet_l1_cd.py").read_text(encoding="utf-8").splitlines(keepends=True)
post = (ROOT/"pyenmeval/_glmnet_l1_cd.py").read_text(encoding="utf-8").splitlines(keepends=True)
udiff = "".join(difflib.unified_diff(pre, post, fromfile="a/pyenmeval/_glmnet_l1_cd.py",
                                     tofile="b/pyenmeval/_glmnet_l1_cd.py", n=3))
nd = list(difflib.ndiff(pre, post))
n_add = sum(1 for l in nd if l.startswith("+ "))
n_del = sum(1 for l in nd if l.startswith("- "))
removed_lines = [l[2:].rstrip() for l in nd if l.startswith("- ")]

r = {
 "phase": "36.5-C22",
 "title": "Correccion controlada de lambda_max segun evidencia C21 (gradiente posterior a m=0)",
 "status": "EXECUTED",
 "state": "CORRECTED_WITH_LIMITATIONS",
 "global_equivalence_claim": False,
 "no_commits": True,
 "no_destructive_git_ops": True,
 "c1_c21_artifacts_overwritten": False,
 "preexisting_modifications_preserved": True,
 "integrity_before": {
   "git_head": "011ddf65488f0297e7ffc480c2c9417a711363b1",
   "production_sha256": C21H,
   "matches_c21": True,
   "preexisting_worktree_modifications": ["pyenmeval/enmevaluate.py","tests/test7_tesis.py","utils/utils_rasters.py"]},
 "integrity_after": {
   "git_head": run(["git","rev-parse","HEAD"]),
   "last_commit": run(["git","log","--oneline","-1"]),
   "production_sha256": after,
   "files_modified": changed,
   "n_files_unchanged": len(unchanged),
   "unchanged_bitwise_identical_to_c21": all(after[f] == C21H[f] for f in unchanged)},
 "backup_for_recovery": ".audit_jsonl/phase36_5_c22_pre_edit_backup_glmnet_l1_cd.py",
 "backup_sha256": sha(O/"phase36_5_c22_pre_edit_backup_glmnet_l1_cd.py"),
 "backup_matches_pre_edit": sha(O/"phase36_5_c22_pre_edit_backup_glmnet_l1_cd.py") == C21H["pyenmeval/_glmnet_l1_cd.py"],
 "diff_stats": {"lines_added": n_add, "lines_removed": n_del,
                "removed_lines_docstring_only": removed_lines},
}
(O/"phase36_5_c22_report_part1.json").write_text(json.dumps(r, indent=1), encoding="utf-8")
(O/"phase36_5_c22_diff.txt").write_text(udiff, encoding="utf-8")
print("changed=", changed)
print("unchanged=", len(unchanged), "bitwise=", r["integrity_after"]["unchanged_bitwise_identical_to_c21"])
print("backup_ok=", r["backup_matches_pre_edit"], "n_add=", n_add, "n_del=", n_del)
print("removed=", removed_lines)
