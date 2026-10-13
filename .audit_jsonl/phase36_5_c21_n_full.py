# C21-N comparacion completa (lambda,beta,a0,npasses,jerr) + analisis de trazas por pasada
import json, re
from pathlib import Path
import numpy as np
ROOT = Path(r"C:/Users/gomez/PyENMeval_V1.0"); O = ROOT/".audit_jsonl"
CASES = [("H", "B"), ("H", "C"), ("C15", "E")]

def loadm(p):
    return np.loadtxt(str(p), delimiter=",", ndmin=2)

comp = {}
for ds, tg in CASES:
    c = {}
    for tag in ["orig", "inst"]:
        lam = np.atleast_1d(np.loadtxt(str(O/f"phase36_5_c21_{ds}{tg}_{tag}_lambda.csv"), delimiter=","))
        beta = loadm(O/f"phase36_5_c21_{ds}{tg}_{tag}_beta.csv")
        a0 = np.atleast_1d(np.loadtxt(str(O/f"phase36_5_c21_{ds}{tg}_{tag}_a0.csv"), delimiter=","))
        c[tag] = {"K": int(lam.size), "lam1": float(lam[0]), "beta_shape": list(beta.shape),
                  "a0": a0.tolist()}
    lo = np.atleast_1d(np.loadtxt(str(O/f"phase36_5_c21_{ds}{tg}_orig_lambda.csv"), delimiter=","))
    li = np.atleast_1d(np.loadtxt(str(O/f"phase36_5_c21_{ds}{tg}_inst_lambda.csv"), delimiter=","))
    bo = loadm(O/f"phase36_5_c21_{ds}{tg}_orig_beta.csv"); bi = loadm(O/f"phase36_5_c21_{ds}{tg}_inst_beta.csv")
    ao = np.atleast_1d(np.loadtxt(str(O/f"phase36_5_c21_{ds}{tg}_orig_a0.csv"), delimiter=","))
    ai = np.atleast_1d(np.loadtxt(str(O/f"phase36_5_c21_{ds}{tg}_inst_a0.csv"), delimiter=","))
    comp[f"{ds}/{tg}"] = {
        "lambda_bitwise": bool(np.array_equal(lo, li)),
        "beta_bitwise": bool(np.array_equal(bo, bi)),
        "a0_bitwise": bool(np.array_equal(ao, ai)),
        "maxdiff_lambda": float(np.max(np.abs(lo - li))),
        "maxdiff_beta": float(np.max(np.abs(bo - bi))),
        "maxdiff_a0": float(np.max(np.abs(ao - ai))),
        "lam1_orig": c["orig"]["lam1"], "lam1_inst": c["inst"]["lam1"],
        "K_orig": c["orig"]["K"], "K_inst": c["inst"]["K"],
    }

# ---------- trazas ----------
irls_re = re.compile(r"^C21IRLS (.*)$")
pass_re = re.compile(r"^C21PASS (.*)$")

def kv(s):
    d = {}
    for tok in s.split():
        if "=" in tok:
            k, v = tok.split("=", 1)
            try:
                d[k] = float(v) if ("." in v or "e" in v.lower()) else int(v)
            except ValueError:
                pass
    return d

traces = {}
for ds, tg in CASES:
    tr = O/f"phase36_5_c21_trace_{ds}{tg}_inst.txt"
    irls, passes = [], []
    for line in tr.read_text().splitlines():
        m1 = irls_re.match(line)
        if m1:
            irls.append(kv(m1.group(1))); continue
        m2 = pass_re.match(line)
        if m2:
            passes.append(kv(m2.group(1)))
    # agrupar pasadas por valor de nlp (monotono creciente) -> detectar m=0
    m0_rows = [r for r in irls if int(r.get("m", -1)) == 0]
    m1_rows = [r for r in irls if int(r.get("m", -1)) == 1]
    lam1 = comp[f"{ds}/{tg}"]["lam1_inst"]
    info = {
        "n_irls_rows": len(irls), "n_pass_rows": len(passes),
        "m0_rows": len(m0_rows), "m1_rows": len(m1_rows),
        "m0_alm": (m0_rows[0]["alm"] if m0_rows else None),
        "m0_alm0": (m0_rows[0]["alm0"] if m0_rows else None),
        "m1_alm0_lambda_max_raw": (m1_rows[0]["alm0"] if m1_rows else None),
        "m1_alm": (m1_rows[0]["alm"] if m1_rows else None),
        "m1_alm_times_alf_check": None,
        "m0_first_dev": (m0_rows[0]["dev"] if m0_rows else None),
        "m0_last_dev": (m0_rows[-1]["dev"] if m0_rows else None),
        "m0_nlp_first": (m0_rows[0]["nlp"] if m0_rows else None),
        "m0_nlp_last": (m0_rows[-1]["nlp"] if m0_rows else None),
        "m1_nlp_last": (m1_rows[-1]["nlp"] if m1_rows else None),
    }
    if info["m1_alm0_lambda_max_raw"]:
        # alm0 = max|g|/vp/max(alpha,1e-3); con alpha=1 -> lambda_max = alm0
        info["lambda_max_from_trace"] = info["m1_alm0_lambda_max_raw"]
        info["grid1_from_trace"] = info["m1_alm"]
        info["fixlam_recon_lam1"] = float(np.exp(2*np.log(lam1)))
    if passes:
        info["pass_dlx_first"] = passes[0].get("dlx")
        info["pass_thr"] = passes[0].get("thr")
        info["pass_nlp_min"] = min(int(p["nlp"]) for p in passes)
        info["pass_nlp_max"] = max(int(p["nlp"]) for p in passes)
        conv_rows = [p for p in passes if p.get("conv") == 1]
        info["n_pass_converged"] = len(conv_rows)
        info["pass_dlx_last"] = passes[-1].get("dlx")
        info["bfree_keys_sample"] = sorted({k for p in passes for k in p if k.startswith("bfree")})[:10]
    traces[f"{ds}/{tg}"] = info

out = {"comparison_orig_vs_inst": comp, "traces": traces}
(O/"phase36_5_c21_full_compare_raw.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(comp, indent=1))
print(json.dumps(traces, indent=1))
