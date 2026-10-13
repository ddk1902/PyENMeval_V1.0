import json
from pathlib import Path

O = Path(__file__).resolve().parent
r = json.loads((O / "_c17_compare.json").read_text(encoding="utf-8"))


def vstr(v):
    if isinstance(v, dict):
        return (f"rel={v.get('rel_diff', float('nan')):.3e} "
                f"{v.get('verdict', v)}")
    return str(v)


for ds in ("H", "C15", "SYN"):
    for tag, c in r["datasets"][ds]["cases"].items():
        h = c["hypotheses"]
        v = h["verdicts"]
        pp = c["python_production"]
        obs = c["R_reference"]["lambda_max_observed"]
        print(f"{ds}/{tag}: obs={obs:.6e} K={c['R_reference']['n_lambdas']}")
        print(f"   NULL_ALL {vstr(v['H_NULL_ALL'])}  "
              f"rel_field={h['H_NULL_ALL_rel_diff']:.3e}")
        if "H_FREE" in h:
            print(f"   FREE     {vstr(v['H_FREE'])}  "
                  f"rel_field={h['H_FREE_rel_diff']:.3e}")
        print(f"   PYnull   rel={pp['rel_diff_vs_R_observed']:.3e} "
              f"{pp['classification']} origin={pp['first_sequence_divergence_origin']} "
              f"idx={pp['first_sequence_divergence_index']}")
