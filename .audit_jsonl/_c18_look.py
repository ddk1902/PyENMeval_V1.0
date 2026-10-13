# .audit_jsonl/_c18_look.py — C18 read-only lookups (no production import side effects)
import json
import pathlib

d = pathlib.Path(r"C:/Users/gomez/PyENMeval_V1.0/.audit_jsonl")
c17 = json.loads((d / "_c17_compare.json").read_text(encoding="utf-8"))
for dn, dv in c17["datasets"].items():
    for tag, cv in dv["cases"].items():
        pp = cv["python_production"]
        tr = cv["trajectory_on_R_grid"]
        print(
            f"{dn}/{tag}: lmax={pp['classification']} "
            f"rel={pp['rel_diff_vs_R_observed']:.3e} "
            f"K={cv['R_reference']['n_lambdas']} "
            f"dbeta={tr['d_beta_path']:.3e} "
            f"deta={tr['d_eta_path']:.3e} "
            f"nsup={tr['n_support_match']} "
            f"firstdiv={tr.get('first_divergence_indices', tr.get('first_divergence'))}"
        )

print("=== trajectory keys ===")
print(list(c17["datasets"]["H"]["cases"]["B"]["trajectory_on_R_grid"].keys()))
print()
print("=== discriminators ===")
for k, v in c17["discriminators"].items():
    s = json.dumps(v, default=str)
    print(k, "->", s[:400])
