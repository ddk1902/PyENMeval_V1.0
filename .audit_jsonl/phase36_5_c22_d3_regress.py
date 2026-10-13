# C22-D3 regresion: secuencias explicitas bitwise + rejilla maxnet max_rel + guardas
import json, sys, warnings, importlib.util
from pathlib import Path
import numpy as np
ROOT = Path(r"C:/Users/gomez/PyENMeval_V1.0"); O = ROOT/".audit_jsonl"
F = ROOT/"tests/fixtures/phase36_4"
sys.path.insert(0, str(ROOT))
from pyenmeval import _glmnet_l1_cd as M
from pyenmeval.maxnet_model import MaxNetModel
spec = importlib.util.spec_from_file_location(
    "glmnet_pre", O/"phase36_5_c22_pre_edit_backup_glmnet_l1_cd.py")
PRE = importlib.util.module_from_spec(spec); sys.modules["glmnet_pre"] = PRE
spec.loader.exec_module(PRE)
def load(p, ndmin=2): return np.loadtxt(p, delimiter=",", ndmin=ndmin)
def lv(p): return np.atleast_1d(np.loadtxt(p, delimiter=","))
def load_ds(ds):
    if ds == "H":  return load(F/"H_mm.csv"), lv(F/"H_p.csv"), lv(F/"H_w.csv")
    return load(O/"_c15_X.csv"), lv(O/"_c15_y.csv"), lv(O/"_c15_w.csv")
CFG = dict(alpha=1.0, thresh=1e-7, standardize=False, intercept=True,
           max_passes=100000, pmin=1e-16)
out = {"explicit_lambda": {}, "maxnet_grid": {}, "guards": {}}

# ---- 1. secuencias explicitas: lambda verbatim + repetibilidad bitwise ----
for tag, ds, tg in [("H_B", "H", "B"), ("C15_E", "C15", "E")]:
    X, y, w = load_ds(ds); pf = lv(O/f"_c17_{ds}_pf_{tg}.csv")
    lamR = lv(O/f"_c17_R_{ds}_{tag and ds}_{tg}_auto_lambda.csv") if False else \
           lv(O/f"_c17_R_{ds}_{tg}_auto_lambda.csv")
    s1 = M.GlmnetL1CD(**CFG).fit(X, y, lamR, sample_weight=w, penalty_factor=pf)
    b1 = np.array([r.beta_final for r in s1.lambda_records_])
    a1 = np.array([r.b0_final for r in s1.lambda_records_])
    lam_out = np.array([r.lam for r in s1.lambda_records_])
    s2 = M.GlmnetL1CD(**CFG).fit(X, y, lamR, sample_weight=w, penalty_factor=pf)
    b2 = np.array([r.beta_final for r in s2.lambda_records_])
    a2 = np.array([r.b0_final for r in s2.lambda_records_])
    out["explicit_lambda"][tag] = {
        "lambda_bitwise_vs_input_grid": bool(np.array_equal(lam_out, lamR)),
        "lambda_max_abs_delta": float(np.max(np.abs(lam_out-lamR))),
        "beta_bitwise_repeat": bool(np.array_equal(b1, b2)),
        "a0_bitwise_repeat": bool(np.array_equal(a1, a2)),
        "npasses": int(s1.passes_), "converged": bool(s1.converged_),
        "K": int(lamR.size)}

# ---- 2. rejilla maxnet: max_rel = 0.0 ----
XH = load(F/"H_mm.csv")
yH = np.array([float(v) for v in (F/"H_p.csv").read_text().split()])
reg = lv(O/"_c17_H_pf_A.csv")
m = MaxNetModel(solver="glmnet").fit(XH, yH, penalty_factor=reg, maxnet_grid=True)
grid_new = np.array([r.lam for r in m.backend_.lambda_records_])
grid_pre = PRE.make_maxnet_lambda_grid(reg, yH)
out["maxnet_grid"] = {
    "K_new": int(grid_new.size), "K_pre": int(grid_pre.size),
    "max_rel_vs_primitive": float(np.max(np.abs(grid_new-grid_pre)/np.abs(grid_pre))),
    "bitwise_vs_pre_edit_primitive": bool(np.array_equal(grid_new, grid_pre)),
    "selected_lambda_index": int(m.backend_.selected_lambda_index_),
    "selected_lambda": float(m.backend_.selected_lambda_)}

# ---- 3. guardas obligatorias ----
with warnings.catch_warnings():
    warnings.simplefilter("ignore")
    vi_new = M.normalize_penalty_factors(np.array([np.inf, 1.0, 1.0, 1.0]), 4)
    vi_pre = PRE.normalize_penalty_factors(np.array([np.inf, 1.0, 1.0, 1.0]), 4)
out["guards"]["penalty_factor_Inf"] = {
    "vp_post": [repr(float(v)) for v in vi_new],
    "vp_pre": [repr(float(v)) for v in vi_pre],
    "unchanged_vs_pre_edit": bool(np.array_equal(
        np.nan_to_num(vi_new, nan=-999.0), np.nan_to_num(vi_pre, nan=-999.0))),
    "n_nan": int(np.sum(np.isnan(vi_new))),
    "status": "PRE-EXISTING: produces NaN instead of raising. NOT altered by C22."}
Xg = np.random.default_rng(0).normal(size=(20, 3))
yg = (np.random.default_rng(1).random(20) > 0.5).astype(float)
def probe(fn):
    try:
        fn(); return {"raised": None}
    except Exception as e:
        return {"raised": type(e).__name__, "msg": str(e)[:80]}
out["guards"]["fit_None_pre"] = probe(lambda: PRE.GlmnetL1CD().fit(Xg, yg, None, sample_weight=np.ones(20)))
out["guards"]["fit_None_post"] = probe(lambda: M.GlmnetL1CD().fit(Xg, yg, None, sample_weight=np.ones(20)))
out["guards"]["MaxNet_lambdas_None_no_grid"] = probe(lambda: MaxNetModel(solver="glmnet").fit(Xg, yg))
out["guards"]["MaxNet_lambdas_None_grid_false_explicit"] = probe(
    lambda: MaxNetModel(solver="glmnet").fit(Xg, yg, maxnet_grid=False))
out["guards"]["post_m0_all_free_rejected"] = probe(
    lambda: M.compute_lambda_max_post_m0(Xg, yg, penalty_factor=np.zeros(3)))
out["guards"]["fit_None_unchanged"] = (
    out["guards"]["fit_None_pre"]["raised"] == out["guards"]["fit_None_post"]["raised"])
(O/"phase36_5_c22_d3_regress.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
