# C21-R analisis del thresh=1e-10: traza m=0/m=1, lambda_max exacto, criterio de convergencia
import json, re
from pathlib import Path
import numpy as np
ROOT = Path(r"C:/Users/gomez/PyENMeval_V1.0"); O = ROOT/".audit_jsonl"
FIX = ROOT/"tests/fixtures/phase36_4"
CASES = [("H", "B"), ("H", "C"), ("C15", "E")]
irls_re = re.compile(r"^C21IRLS (.*)$"); pass_re = re.compile(r"^C21PASS (.*)$")
def kv(s):
    d = {}
    for tok in s.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            try: d[k] = float(v) if ("." in v or "e" in v.lower()) else int(v)
            except ValueError: pass
    return d
def load_ds(ds):
    if ds == "H":
        return (np.loadtxt(FIX/"H_mm.csv", delimiter=","),
                np.array([float(x) for x in (FIX/"H_p.csv").read_text().split()]),
                np.array([float(x) for x in (FIX/"H_w.csv").read_text().split()]))
    return (np.loadtxt(O/"_c15_X.csv", delimiter=","), np.loadtxt(O/"_c15_y.csv", delimiter=","),
            np.loadtxt(O/"_c15_w.csv", delimiter=","))

res = {}
for ds, tg in CASES:
    for tag in ["inst", "inst_t10"]:
        tr = O/f"phase36_5_c21_trace_{ds}{tg}_{tag}.txt"
        if not tr.exists(): continue
        irls, passes = [], []
        for line in tr.read_text().splitlines():
            if (m := irls_re.match(line)): irls.append(kv(m.group(1)))
            elif (m := pass_re.match(line)): passes.append(kv(m.group(1)))
        if not irls: continue
        m0 = [r for r in irls if int(r.get("m", -1)) == 0]
        m1 = [r for r in irls if int(r.get("m", -1)) == 1]
        X, y, w = load_ds(ds); X = np.asarray(X, float); n, p = X.shape
        y = np.asarray(y, float); w = np.asarray(w, float); w = w/w.sum()
        pf = np.loadtxt(O/f"_c17_{ds}_pf_{tg}.csv", delimiter=","); vp = pf*p/np.sum(pf)
        lam = np.atleast_1d(np.loadtxt(O/f"phase36_5_c21_{ds}{tg}_{tag}_lambda.csv", delimiter=","))
        r = {"thr": 1e-10 if tag.endswith("t10") else 1e-7,
             "K": int(lam.size), "R_lambda1": (float(lam[0]) if np.isfinite(lam[0]) else None),
             "n_irls": len(irls), "n_cd_passes": len(passes),
             "m0_alm": (m0[0]["alm"] if m0 else None),
             "m0_alm0": (m0[0]["alm0"] if m0 else None),
             "lambda_max_alm0_m1": (m1[0]["alm0"] if m1 else None),
             "grid1_alm_m1": (m1[0]["alm"] if m1 else None),
             "m0_cd_passes": (int(m0[-1]["nlp"]) if m0 else None),
             "m0_dev_first": (m0[0]["dev"] if m0 else None),
             "m0_dev_last": (m0[-1]["dev"] if m0 else None),
             "m0_b0_first": (m0[0]["b0"] if m0 else None),
             "m0_b0_last": (m0[-1]["b0"] if m0 else None),
             "m0_free_last": ({k: v for k, v in m0[-1].items() if k.startswith("free") and not k.startswith("g")} if m0 else None),
             "m1_gfree_first": ({k: v for k, v in m1[0].items() if k.startswith("gfree")} if m1 else None),
             "jerr_proxy_maxit": (len(passes) >= 100000),
             }
        if m1 and m0:
            alf = m1[0]["alm"]/m1[0]["alm0"]
            r["alf"] = alf
            r["fixlam_recon"] = float(np.exp(2*np.log(m1[0]["alm"]) - np.log(m1[0]["alm"]*alf)))
            if np.isfinite(lam[0]) and r["fixlam_recon"]:
                r["fixlam_rel_vs_R"] = abs(r["fixlam_recon"]-float(lam[0]))/abs(float(lam[0]))
            r["lmax_rel_vs_R_lambda1"] = (abs(m1[0]["alm0"]-float(lam[0]))/abs(float(lam[0]))
                                          if np.isfinite(lam[0]) else None)
        # pasadas CD de m=0
        if m0 and passes:
            end = int(m0[-1]["nlp"])
            pm = [x for x in passes if int(x["nlp"]) <= end]
            r["m0_pass_rows"] = len(pm)
            r["m0_first_pass"] = pm[0] if pm else None
            r["m0_last_pass"] = pm[-1] if pm else None
            r["m0_n_converged"] = sum(1 for x in pm if x.get("conv") == 1)
        res[f"{ds}/{tg}|thr={r['thr']:g}"] = r
(O/"phase36_5_c21_thresh10_analysis_raw.json").write_text(json.dumps(res, indent=1), encoding="utf-8")
print(json.dumps(res, indent=1))
