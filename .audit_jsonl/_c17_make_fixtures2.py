"""C17 fixtures part 2: spec-exact D/E cases.

Dpos: all penalty factors positive and NON-UNIFORM (C17 spec case D).
Epos: one pf=0 plus non-uniform positives (C17 spec case E).

Both reuse the unchanged X / y / w of each dataset. The non-uniform pattern is
the first p entries of the existing (validated) `_c17_{ds}_pf_D.csv` vectors,
whose positive part was already generated deterministically in part 1; the
appended correlated column and its pf=0 are dropped. Epos zeroes pf[0].
No existing artifact is overwritten: the script aborts if a target exists.
"""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
O = ROOT / ".audit_jsonl"


def sha256(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest().upper()


def load_vec(path):
    return np.loadtxt(path, delimiter=",", ndmin=1)


def main():
    fix = json.loads((O / "_c17_fixtures.json").read_text(encoding="utf-8"))
    out = {"note": "C17 Dpos/Epos (spec-exact cases D/E); X,y,w unchanged",
           "datasets": {}}
    for ds in ("H", "C15", "SYN"):
        p = fix["datasets"][ds]["p"]
        pf_D = load_vec(O / f"_c17_{ds}_pf_D.csv")
        base = pf_D[:p]
        if not np.all(base > 0):
            raise SystemExit(f"{ds}: first p entries of pf_D not all positive")
        Dpos = base.copy()
        Epos = base.copy()
        Epos[0] = 0.0  # free column 0 (largest |null grad| on C15/SYN)
        for tag, vec in (("Dpos", Dpos), ("Epos", Epos)):
            fp = O / f"_c17_{ds}_pf_{tag}.csv"
            if fp.exists():
                raise SystemExit(f"refusing to overwrite {fp}")
            np.savetxt(fp, vec, fmt="%.17g")
        # self-contained: compute the weighted null gradient for column 0
        if ds == "H":
            Xt = np.loadtxt(ROOT / "tests/fixtures/phase36_4/H_mm.csv",
                            delimiter=",")
            yt = np.loadtxt(ROOT / "tests/fixtures/phase36_4/H_p.csv",
                            ndmin=1)
            wt = np.loadtxt(ROOT / "tests/fixtures/phase36_4/H_w.csv",
                            ndmin=1)
        elif ds == "C15":
            Xt = load_vec(O / "_c15_X.csv").reshape(-1, p)
            yt = load_vec(O / "_c15_y.csv")
            wt = load_vec(O / "_c15_w.csv")
        else:
            Xt = load_vec(O / "_c17_SYN_X.csv").reshape(-1, p)
            yt = load_vec(O / "_c17_SYN_y.csv")
            wt = load_vec(O / "_c17_SYN_w.csv")
        pbar = float(wt @ yt / wt.sum())
        g0 = float(Xt[:, 0] @ (wt * (yt - pbar)))
        out["datasets"][ds] = {
            "p": int(p),
            "Dpos_pf": [repr(float(v)) for v in Dpos],
            "Epos_pf": [repr(float(v)) for v in Epos],
            "Epos_free_index": 0,
            "Epos_free_null_grad": g0,
            "construction": (
                "Dpos = first p entries of the existing _c17_" + ds +
                "_pf_D.csv (non-uniform positives; the appended correlated "
                "column and its pf=0 are dropped). Epos = Dpos with pf[0]=0. "
                "X, y, w are the unchanged original inputs."),
            "sha256": {
                "Dpos": sha256(O / f"_c17_{ds}_pf_Dpos.csv"),
                "Epos": sha256(O / f"_c17_{ds}_pf_Epos.csv"),
            },
        }
        print(ds, "Dpos/Epos written, p=", p, "free grad[0]=", g0)

    (O / "_c17_fixtures2.json").write_text(json.dumps(out, indent=2),
                                           encoding="utf-8")
    print("wrote _c17_fixtures2.json")


if __name__ == "__main__":
    main()
