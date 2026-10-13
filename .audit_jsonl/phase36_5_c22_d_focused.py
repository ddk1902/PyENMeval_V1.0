# C22-D pruebas focalizadas + regresion de secuencias explicitas y rejilla maxnet
import json, sys, warnings
from pathlib import Path
import numpy as np
ROOT = Path(r"C:/Users/gomez/PyENMeval_V1.0")
sys.path.insert(0, str(ROOT))
from pyenmeval import _glmnet_l1_cd as M
from pyenmeval.maxnet_model import MaxNetModel
O = ROOT/".audit_jsonl"; F = ROOT/"tests/fixtures/phase36_4"
def load(p, ndmin=2): return np.loadtxt(p, delimiter=",", ndmin=ndmin)
def lv(p): return np.atleast_1d(np.loadtxt(p, delimiter=","))
def load_ds(ds):
    if ds == "H":  return load(F/"H_mm.csv"), lv(F/"H_p.csv"), lv(F/"H_w.csv")
    if ds == "C15": return load(O/"_c15_X.csv"), lv(O/"_c15_y.csv"), lv(O/"_c15_w.csv")
    return load(O/"_c17_SYN_X.csv"), lv(O/"_c17_SYN_y.csv"), lv(O/"_c17_SYN_w.csv")
CFG = dict(alpha=1.0, thresh=1e-7, standardize=False, intercept=True,
           max_passes=100000, pmin=1e-16)
out = {"focused": {}, "explicit_lambda": {}, "maxnet_grid": {}, "guards": {}}

# ---------- 1. casos obligatorios focales: lambda_max, coef, a0, eta, pasadas ----------
for ds, tg in [("H","B"), ("H","C"), ("C15","E")]:
    X, y, w = load_ds(ds)
    pf = lv(O/f"_c17_{ds}_pf_{tg}.csv")
    lamR = lv(O/f"_c17_R_{ds}_{tg}_auto_lambda.csv")
    B_R = load(O/f"_c17_R_{ds}_{tg}_auto_beta.csv")
    a0_R = lv(O/f"_c17_R_{ds}_{tg}_auto_a0.csv")
    lmax, diag = M.compute_lambda_max_post_m0(X, y, sample_weight=w, penalty_factor=pf)
    seq = M.make_lambda_sequence(lmax, 100, 0.01 if X.shape[0] < X.shape[1] else 1e-4)
    sol = M.GlmnetL1CD(**CFG).fit(X, y, lamR, sample_weight=w, penalty_factor=pf)
    beta_py = np.array([r.beta_final for r in sol.lambda_records_])
    a0_py = np.array([r.b0_final for r in sol.lambda_records_])
    K = min(len(lamR), beta_py.shape[0])
    # convencion EXACTA de C17 (_c17_compare.py traj_compare L164-167):
    # beta interno se compara directo; a0 se mapea a la escala original via xm.
    xm = np.asarray(sol.standardization_.xm, dtype=float)
    a0_map = a0_py[:K] - (xm[:, None] * beta_py[:K].T).sum(axis=0)
    py_eta = a0_map[None, :] + X @ beta_py[:K].T
    R_eta = a0_R[:K][None, :] + X @ B_R[:K].T
    out["focused"][f"{ds}/{tg}"] = {
        "lambda_max": lmax, "R_lambda1": float(lamR[0]),
        "rel": abs(lmax-float(lamR[0]))/abs(float(lamR[0])),
        "grid_max_rel": float(np.max(np.abs(seq[:K]-lamR[:K])/np.abs(lamR[:K]))),
        "d_beta_path": float(np.max(np.abs(beta_py[:K]-B_R[:K]))),
        "d_a0_path": float(np.max(np.abs(a0_map-a0_R[:K]))),
        "d_eta_path": float(np.max(np.abs(py_eta-R_eta))),
        "n_support_match": int(sum(1 for m in range(K)
            if set(np.flatnonzero(beta_py[m] != 0.0).tolist())
            == set(np.flatnonzero(B_R[m] != 0.0).tolist()))),
        "npasses_py": int(sol.passes_), "converged": bool(sol.converged_),
        "m0_passes": diag["n_passes_m0"], "m0_converged": diag["converged_m0"],
        "free_indices": diag["free_indices"], "free_coef_m0": diag["free_coef_m0"],
    }

# ---------- 2. todos los factores positivos ----------
X, y, w = load_ds("C15")
pf_pos = np.abs(lv(O/"_c17_C15_pf_Dpos.csv"))
lm_pos, d_pos = M.compute_lambda_max_post_m0(X, y, sample_weight=w, penalty_factor=pf_pos)
lamR_pos = lv(O/"_c17_R_C15_Dpos_auto_lambda.csv")
out["focused"]["C15/Dpos_all_positive"] = {
    "n_free_pf0": int((pf_pos == 0).sum()), "lambda_max": lm_pos,
    "R_lambda1": float(lamR_pos[0]),
    "rel": abs(lm_pos-float(lamR_pos[0]))/abs(float(lamR_pos[0])),
    "m0_passes": d_pos["n_passes_m0"]}

# ---------- 3. intercept / standardize en las configs ya validadas ----------
Xh, yh, wh = load_ds("H"); pfh = lv(O/"_c17_H_pf_B.csv")
out["focused"]["H_B_intercept_standardize_variants"] = {
    f"intercept={intr},standardize={stdf}": float(M.compute_lambda_max_post_m0(
        Xh, yh, sample_weight=wh, penalty_factor=pfh,
        standardize=stdf, intercept=intr)[0])
    for intr in (True, False) for stdf in (False, True)}
(O/"phase36_5_c22_d_part1.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
