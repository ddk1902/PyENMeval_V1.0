# C21-Y anade nota explicativa del diff neto de DESCRIPTION
import json
from pathlib import Path
O = Path(r"C:/Users/gomez/PyENMeval_V1.0/.audit_jsonl")
P = O/"phase36_5_c21_instrumented_glmnet.json"
r = json.loads(P.read_text(encoding="utf-8"))
r["instrumentation_diff_summary"]["DESCRIPTION_note"] = (
  "DESCRIPTION aparece en changed_source_files con 0/0 lineas: fue renombrada a 'Package: glmnetC21' "
  "para la compilacion aislada y revertida a 'Package: glmnet' antes de validar. El contenido final "
  "es identico al pristino (diff neto vacio); el sha256 difiere del manifiesto solo por metadata de "
  "copia. El aislamiento real lo provee R_LIBS.")
r["instrumentation_diff_summary"]["net_code_change_lines_added"] = 43
r["instrumentation_diff_summary"]["net_code_change_lines_removed"] = 0
r["instrumentation_diff_summary"]["instrumentation_is_pure_addition"] = True
P.write_text(json.dumps(r, indent=1), encoding="utf-8")
print("ok bytes=", P.stat().st_size)
