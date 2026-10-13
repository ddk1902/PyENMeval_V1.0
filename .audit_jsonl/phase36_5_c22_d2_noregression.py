# C22-D2 prueba de no-regresion: trayectorias con el modulo PRE-EDIT vs POST-EDIT
# Carga el backup (codigo previo) y el actual como modulos independientes y
# compara beta/a0/eta sobre las rejillas R exactas. Deben ser BITWISE iguales.
import json, sys, importlib.util
from pathlib import Path
import numpy as np
ROOT = Path(r"C:/Users/gomez/PyENMeval_V1.0"); O = ROOT/".audit_jsonl"
F = ROOT/"tests/fixtures/phase36_4"
def load(p, ndmin=2): return np.loadtxt(p, delimiter=",", ndmin=ndmin)
def lv(p): return np.atleast_1d(np.loadtxt(p, delimiter=","))
def load_ds(ds):
    if ds == "H":  return load(F/"H_mm.csv"), lv(F/"H_p.csv"), lv(F/"H_w.csv")
    return load(O/"_c15_X.csv"), lv(O/"_c15_y.csv"), lv(O/"_c15_w.csv")

spec = importlib.util.spec_from_file_location(
    "glmnet_pre", O/"phase36_5_c22_pre_edit_backup_glmnet_l1_cd.py")
PRE = importlib.util.module_from_spec(spec)
sys.modules["glmnet_pre"] = PRE
spec.loader.exec_module(PRE)
sys.path.insert(0, str(ROOT))
from pyenmeval import _glmnet_l1_cd as POST

CFG = dict(alpha=1.0, thresh=1e-7, standardize=False, intercept=True,
           max_passes=100000, pmin=1e-16)
out = {}
for ds, tg in [("H","B"), ("H","C"), ("C15","E")]:
    X, y, w = load_ds(ds); pf = lv(O/f"_c17_{ds}_pf_{tg}.csv")
    lamR = lv(O/f"_c17_R_{ds}_{tg}_auto_lambda.csv")
    B_R = load(O/f"_c17_R_{ds}_{tg}_auto_beta.csv"); a0_R = lv(O/f"_c17_R_{ds}_{tg}_auto_a0.csv")
    def run(M):
        s = M.GlmnetL1CD(**CFG).fit(X, y, lamR, sample_weight=w, penalty_factor=pf)
        return (np.array([r.beta_final for r in s.lambda_records_]),
                np.array([r.b0_final for r in s.lambda_records_]),
                np.asarray(s.standardization_.xm, float), int(s.passes_),
                bool(s.converged_))
    bp, ap, xmp, np_, cp = run(PRE)
    bq, aq, xmq, nq_, cq = run(POST)
    amap_p = ap - (xmp[:, None]*bp.T).sum(axis=0)
    amap_q = aq - (xmq[:, None]*bq.T).sum(axis=0)
    out[f"{ds}/{tg}"] = {
        "beta_bitwise_pre_vs_post": bool(np.array_equal(bp, bq)),
        "a0_bitwise_pre_vs_post": bool(np.array_equal(ap, aq)),
        "npasses_pre": np_, "npasses_post": nq_,
        "converged_pre": cp, "converged_post": cq,
        # divergencia PRE-EXISTENTE frente a R (no introducida por C22)
        "d_beta_vs_R_pre": float(np.max(np.abs(bp-B_R))),
        "d_beta_vs_R_post": float(np.max(np.abs(bq-B_R))),
        "d_a0_vs_R_pre": float(np.max(np.abs(amap_p-a0_R))),
        "d_a0_vs_R_post": float(np.max(np.abs(amap_q-a0_R))),
    }
    # igualdad de las primitivas que C22 NO tocó
    std_p = PRE.weighted_standardize(X, w/w.sum(), intr=True, isd=False)
    std_q = POST.weighted_standardize(X, w/w.sum(), intr=True, isd=False)
    nl_p = PRE.compute_null_state(std_p.Xs, y, w/w.sum(), has_intercept=True)
    nl_q = POST.compute_null_state(std_q.Xs, y, w/w.sum(), has_intercept=True)
    vp_p = PRE.normalize_penalty_factors(pf, X.shape[1])
    vp_q = POST.normalize_penalty_factors(pf, X.shape[1])
    out[f"{ds}/{tg}"]["untouched_primitives_bitwise"] = bool(
        np.array_equal(nl_p.grad, nl_q.grad) and np.array_equal(vp_p, vp_q)
        and PRE.compute_lambda_max(nl_p.grad, vp_p, std_p.ju, 1.0)
            == POST.compute_lambda_max(nl_q.grad, vp_q, std_q.ju, 1.0))
    # make_lambda_sequence intacta
    lp = PRE.compute_lambda_max(nl_p.grad, vp_p, std_p.ju, 1.0)
    out[f"{ds}/{tg}"]["make_lambda_sequence_bitwise"] = bool(np.array_equal(
        PRE.make_lambda_sequence(lp, 100, 0.01 if X.shape[0] < X.shape[1] else 1e-4),
        POST.make_lambda_sequence(lp, 100, 0.01 if X.shape[0] < X.shape[1] else 1e-4)))
allok = all(v["beta_bitwise_pre_vs_post"] and v["a0_bitwise_pre_vs_post"]
            and v["untouched_primitives_bitwise"] and v["make_lambda_sequence_bitwise"]
            and v["npasses_pre"] == v["npasses_post"] for v in out.values())
(O/"phase36_5_c22_d2_noregression.json").write_text(
    json.dumps({"pre_edit_vs_post_edit_identical": allok, "per_case": out}, indent=1),
    encoding="utf-8")
print("IDENTICAL_PRE_VS_POST=", allok)
print(json.dumps(out, indent=1))
