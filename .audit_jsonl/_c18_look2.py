# .audit_jsonl/_c18_look2.py — C18 read-only lookups (trajectory classifications + C17 findings)
import json
import pathlib

d = pathlib.Path(r"C:/Users/gomez/PyENMeval_V1.0/.audit_jsonl")
c17 = json.loads((d / "_c17_compare.json").read_text(encoding="utf-8"))
print("=== trajectory classification per case ===")
for dn, dv in c17["datasets"].items():
    for tag, cv in dv["cases"].items():
        tr = cv["trajectory_on_R_grid"]
        print(
            f"{dn}/{tag}: {tr['classification']} "
            f"first_support_div={tr['first_support_divergence']} "
            f"R_npasses={tr['R_npasses']} py_passes={tr['py_passes']}"
        )

aud = json.loads(
    (d / "phase36_5_c17_lambda_max_penalty_factor_zero_audit.json").read_text(
        encoding="utf-8"
    )
)
print()
print("=== r_lambda_max_findings ===")
for f in aud["r_lambda_max_findings"]:
    print(f"[{f['id']}] {f['status']}")
    print("   ", f["finding"][:600])
print()
print("=== classification_summary ===")
print(json.dumps(aud["classification_summary"], indent=1, default=str)[:1500])
print()
print("=== limitations ===")
for x in aud.get("limitations", []):
    print(" -", x[:300])
print()
print("=== recommended_next_step ===")
print(aud.get("recommended_next_step"))
