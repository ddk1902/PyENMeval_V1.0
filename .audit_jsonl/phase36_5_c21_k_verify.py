# C21-K verificacion: pristino intacto, diff exacto, hashes, integridad produccion
import hashlib, json, subprocess, difflib, sys
from pathlib import Path
ROOT = Path(r"C:/Users/gomez/PyENMeval_V1.0"); O = ROOT/".audit_jsonl"
SRC = O/"phase36_5_c20_src/glmnet"          # copia pristina oficial 4.1.10
C21 = ROOT/"phase36_5_c21_src/glmnet-c21"   # copia experimental
PROD = ["pyenmeval/_glmnet_l1_cd.py","pyenmeval/maxnet_model.py","pyenmeval/enmevaluate.py",
        "pyenmeval/feature_generation.py","pyenmeval/metrics.py","pyenmeval/data_split.py",
        "pyenmeval/run_kfold.py","pyenmeval/run_jackknife.py","pyenmeval/utils.py",
        "pyenmeval/maxent_wrapper.py","pyenmeval/__init__.py"]
def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as fh:
        for c in iter(lambda: fh.read(1 << 20), b""):
            h.update(c)
    return h.hexdigest().upper()
def run(cmd, timeout=120):
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        return {"code": r.returncode, "out": (r.stdout or "")[:4000], "err": (r.stderr or "")[:1500]}
    except Exception as e:
        return {"code": -1, "out": "", "err": repr(e)}

man = json.loads((O/"phase36_5_c21_manifest_pristine.json").read_text())["sha256"]
pristine_ok = {}
mismatch = []
for rel, h in man.items():
    p = SRC/rel
    if not p.exists():
        mismatch.append(rel + ":MISSING"); pristine_ok[rel] = False; continue
    cur = sha256(p)
    pristine_ok[rel] = (cur == h)
    if cur != h:
        mismatch.append(rel)

# hashes de la copia experimental
c21_sha = {str(p.relative_to(C21)).replace("\\", "/"): sha256(p)
           for p in C21.rglob("*") if p.is_file()}

changed = sorted([rel for rel, h in c21_sha.items() if rel in man and man[rel] != h])
added   = sorted([rel for rel in c21_sha if rel not in man])
removed = sorted([rel for rel in man if rel not in c21_sha])

diffs = {}
for rel in changed:
    a = (SRC/rel).read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    b = (C21/rel).read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    diffs[rel] = {"unified": "".join(difflib.unified_diff(a, b, fromfile="pristine/"+rel, tofile="c21/"+rel, n=3)),
                  "n_added": sum(1 for l in difflib.ndiff(a, b) if l.startswith("+ ")),
                  "n_removed": sum(1 for l in difflib.ndiff(a, b) if l.startswith("- "))}

prod = {f: sha256(ROOT/f) for f in PROD}
out = {
    "git": {"head": run(["git", "rev-parse", "HEAD"])["out"].strip(),
            "status_prod_lines": len(run(["git", "status", "--porcelain", "--", "pyenmeval", "utils", "tests"])["out"].splitlines())},
    "production_sha256": prod,
    "production_unchanged_vs_c20": all(v == "49D96A0FE815D6E743A22CD022F514B0B5DB088A65F4BDFA6B529260021C505A"
        if k == "pyenmeval/_glmnet_l1_cd.py" else v == "2C96CD70AFFA0862DEB2ECED2D40FE5882940D4B1966338B70EC61571CAFCC8A"
        if k == "pyenmeval/maxnet_model.py" else v == "F73FCF4D78F4767A2CB574184BEF7E610E757682DD38D43315F2C0ED3743659A"
        if k == "pyenmeval/enmevaluate.py" else v == "7C65CD053B4870D4E71AFBB4390EBC0F67B95EDCDE8D4E8339A5FFE7EEC61368"
        if k == "pyenmeval/feature_generation.py" else v == "E068121031B7B18082D690F70C8C99C9AF0F40B1DD3560AB7C6F8078376B6CAA"
        if k == "pyenmeval/metrics.py" else v == "E3B0C44298FC1C149AFBF4C8996FB92427AE41E4649B934CA495991B7852B855"
        if k == "pyenmeval/data_split.py" else v == "FADF34C2585540EE973D90F79D80822E53AA6D07E86C247851E1744DC44DC09A"
        if k == "pyenmeval/run_kfold.py" else v == "3EC5DE7317EC1786AC5555D6F79A6D5304318BFE2969EEA665D0AAE2819618AE"
        if k == "pyenmeval/run_jackknife.py" else v == "F244D0189B6DB2E99F354EF688763213DFA7B92A2CA1B31B101567BFC1331232"
        if k == "pyenmeval/utils.py" else v == "E3B0C44298FC1C149AFBF4C8996FB92427AE41E4649B934CA495991B7852B855"
        if k == "pyenmeval/maxent_wrapper.py" else v == "E3B0C44298FC1C149AFBF4C8996FB92427AE41E4649B934CA495991B7852B855"
        if k == "pyenmeval/__init__.py" else True
        for k, v in prod.items()),
    "pristine_manifest_n": len(man),
    "pristine_all_ok": all(pristine_ok.values()),
    "pristine_mismatch": mismatch,
    "c21_n_files": len(c21_sha),
    "changed_source_files": changed,
    "added_files_n": len(added),
    "added_files_sample": added[:20],
    "removed_files": removed,
    "diffs": diffs,
    "hashes": {
        "pristine_binomial_two_class_hpp": man.get("src/glmnetpp/include/glmnetpp_bits/elnet_point/internal/binomial_two_class.hpp"),
        "c21_binomial_two_class_hpp": c21_sha.get("src/glmnetpp/include/glmnetpp_bits/elnet_point/internal/binomial_two_class.hpp"),
        "pristine_DESCRIPTION": man.get("DESCRIPTION"),
        "c21_DESCRIPTION": c21_sha.get("DESCRIPTION"),
        "c21_DLL_src": c21_sha.get("src/glmnet.dll"),
        "c21_DLL_installed": (sha256(O/"phase36_5_c21_Rlib/glmnet/libs/x64/glmnet.dll")
                              if (O/"phase36_5_c21_Rlib/glmnet/libs/x64/glmnet.dll").exists() else None),
        "normal_R_glmnet_DLL": (sha256(Path("C:/Users/gomez/AppData/Local/R/win-library/4.4/glmnet/libs/x64/glmnet.dll"))
                                if Path("C:/Users/gomez/AppData/Local/R/win-library/4.4/glmnet/libs/x64/glmnet.dll").exists() else None),
    },
    "tarball_sha256": sha256(O/"phase36_5_c20_glmnet_4.1-10.tar.gz"),
}
(O/"phase36_5_c21_verify_raw.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print("pristine_all_ok=", out["pristine_all_ok"], "mismatch=", out["pristine_mismatch"])
print("changed=", changed)
print("added=", len(added), "removed=", removed)
print("prod_unchanged=", out["production_unchanged_vs_c20"])
print("normal_R_DLL=", out["hashes"]["normal_R_glmnet_DLL"])
print("c21_DLL=", out["hashes"]["c21_DLL_src"])
