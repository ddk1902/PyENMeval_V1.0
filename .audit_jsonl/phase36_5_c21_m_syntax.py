# C21-M compila elnet_exp.cpp aislado para capturar el error exacto (sin tocar R)
import subprocess, os
from pathlib import Path
C21 = Path(r"C:/Users/gomez/PyENMeval_V1.0/phase36_5_c21_src/glmnet-c21")
O = Path(r"C:/Users/gomez/PyENMeval_V1.0/.audit_jsonl")
MINGW = Path(r"C:/RBuildTools/4.4/x86_64-w64-mingw32.static.posix/bin")
cmd = ["g++", "-std=gnu++17",
       "-IC:/PROGRA~1/R/R-44~1.2/include", "-DNDEBUG",
       "-IC:/Users/gomez/AppData/Local/R/win-library/4.4/RcppEigen/include",
       "-IC:/Users/gomez/AppData/Local/R/win-library/4.4/Rcpp/include",
       "-IC:/Users/gomez/AppData/Local/R/win-library/4.4/Matrix/include",
       '-IC:/RBuildTools/4.4/x86_64-w64-mingw32.static.posix/include',
       "-Iglmnetpp/include", "-Iglmnetpp/src", "-Iglmnetpp/test",
       "-DEIGEN_PERMANENTLY_DISABLE_STUPID_WARNINGS",
       "-O0", "-fsyntax-only", "elnet_exp.cpp"]
env = dict(os.environ); env["PATH"] = str(MINGW) + os.pathsep + env["PATH"]
r = subprocess.run([str(MINGW/"g++.exe")] + cmd[1:], cwd=str(C21/"src"), capture_output=True, text=True,
                   timeout=1800, env=env)
(O/"phase36_5_c21_syntax.log").write_text(
    "RC=%d\nSTDERR(all):\n%s\n" % (r.returncode, (r.stderr or "")[:60000]),
    encoding="utf-8")
errs = [l for l in (r.stderr or "").splitlines() if "error:" in l]
print("RC=", r.returncode, "n_errors=", len(errs))
for l in errs[:15]:
    print(l.strip()[:400])
