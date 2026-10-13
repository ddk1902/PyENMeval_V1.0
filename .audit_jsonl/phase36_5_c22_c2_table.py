import json
from pathlib import Path
d = json.loads((Path(r"C:/Users/gomez/PyENMeval_V1.0/.audit_jsonl/phase36_5_c22_c_regression22.json")).read_text())["per_case"]
print(f"{'case':10s} {'free':>4s} {'K_R':>4s} {'rel_before':>12s} {'rel_after':>11s} {'m0pass':>7s} {'seq_before':>11s} {'seq_after':>10s} {'firstDiv':>8s} class")
for k, v in d.items():
    print(f"{k:10s} {v['n_free_pf0']:4d} {v['K_R']:4d} {v['before']['rel']:12.3e} "
          f"{v['after']['rel']:11.3e} {v['m0_passes']:7d} {v['before']['seq_max_rel']:11.3e} "
          f"{v['after']['seq_max_rel']:10.3e} {str(v['after']['first_div_m']):>8s} {v['final_class']}")
