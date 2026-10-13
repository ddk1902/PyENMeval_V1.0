# C21-S: determina EXACTAMENTE que gradiente usa glmnet para lambda_max
# Hipotesis: g usado = residuo post-m0 (libres ajustados, penalizados en 0).
# Se reconstruye eta de varias formas y se compara con el lambda_max trazado.
import json, re
from pathlib import Path
import numpy as np
ROOT = Path(r"C:/Users/gomez/PyENMeval_V1.0"); O = ROOT/".audit_jsonl"
FIX = ROOT/"tests/fixtures/phase36_4"
CASES = [("H", "B"), ("H", "C"), ("C15", "E")]
irls_re = re.compile(r"^C21IRLS (.*)$")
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

out = {}
for ds, tg in CASES:
    X, y, w = load_ds(ds); X = np.asarray(X, float); n, p = X.shape
    y = np.asarray(y, float); wraw = np.asarray(w, float)
    for wname, ww in [("w_raw", wraw), ("w_norm", wraw/wraw.sum())]:
        pf = np.loadtxt(O/f"_c17_{ds}_pf_{tg}.csv", delimiter=",")
        vp = pf*p/np.sum(pf)
        irls = [kv(m.group(1)) for line in (O/f"phase36_5_c21_trace_{ds}{tg}_inst.txt").read_text().splitlines()
                if (m := irls_re.match(line))]
        m0 = [r for r in irls if int(r.get("m", -1)) == 0]
        m1 = [r for r in irls if int(r.get("m", -1)) == 1]
        if not m1: continue
        lmax = m1[0]["alm0"]
        last = m0[-1]; b0 = last["b0"]
        beta = np.zeros(p)
        for k, v in last.items():
            if k.startswith("free") and not k.startswith("g"): beta[int(k[4:])] = v
        fmax = float(np.log(1.0/1e-16 - 1.0)); fmin = -fmax
        eta = b0 + X @ beta
        q = np.where(eta < fmin, 0.0, np.where(eta > fmax, 1.0, 1.0/(1.0+np.exp(-np.clip(eta, fmin, fmax)))))
        rr = ww*(y-q)
        g = X.T @ rr
        pen = [j for j in range(p) if vp[j] > 0]
        rec = float(max(abs(g[j])/vp[j] for j in pen))
        # variante: sin clamp
        q2 = 1.0/(1.0+np.exp(-np.clip(eta, -700, 700)))
        g2 = X.T @ (ww*(y-q2))
        rec2 = float(max(abs(g2[j])/vp[j] for j in pen))
        # variante: sin recalcular q, usar residuo del paso final de CD (desconocido) -> null grad
        pbar = float(np.sum(ww*y)); gn = X.T @ (ww*(y-pbar))
        recn = float(max(abs(gn[j])/vp[j] for j in pen))
        key = f"{ds}/{tg}|w={wname}"
        out[key] = {
            "lambda_max_trace": lmax,
            "post_m0_clamp": rec, "post_m0_rel": abs(rec-lmax)/lmax,
            "post_m0_noclamp": rec2, "post_m0_noclamp_rel": abs(rec2-lmax)/lmax,
            "null_grad": recn, "null_rel": abs(recn-lmax)/lmax,
            "gfree_trace": {k: v for k, v in m1[0].items() if k.startswith("gfree")},
            "gfree_recon": {f"j{int(k[4:])}": float(g[int(k[4:])])
                            for k in last if k.startswith("free") and not k.startswith("g")},
        }
(O/"phase36_5_c21_grad_source_raw.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
print(json.dumps(out, indent=1))
