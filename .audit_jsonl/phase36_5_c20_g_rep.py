# C20-G final parte 2: fuente + trazas + H1-H5 + cierre
import json
from pathlib import Path
ROOT=Path(r"C:/Users/gomez/PyENMeval_V1.0"); O=ROOT/".audit_jsonl"
rep=json.loads((O/"phase36_5_c20_rep1.json").read_text(encoding="utf-8"))
base=json.loads((O/"phase36_5_c20_baseline_raw.json").read_text(encoding="utf-8"))
obs=json.loads((O/"phase36_5_c20_obs_raw.json").read_text(encoding="utf-8"))
import hashlib
def sha256(p):
    h=hashlib.sha256()
    with open(p,"rb") as fh:
        for c in iter(lambda: fh.read(1<<20), b""): h.update(c)
    return h.hexdigest().upper()
SRC="phase36_5_c20_src/glmnet"
rep["source"]={"tarball_url":"https://cran.r-project.org/src/contrib/Archive/glmnet/glmnet_4.1-10.tar.gz","tarball_sha256":sha256(O/"phase36_5_c20_glmnet_4.1-10.tar.gz"),"pristine_copy":".audit_jsonl/"+SRC,"instrumented_copy":None,"files":{"normalize_penalty":"src/glmnetpp/include/glmnetpp_bits/elnet_driver/base.hpp L10-14: vq=max(vq,0); vq*=n/vq.sum()","lambda_max":"src/glmnetpp/include/glmnetpp_bits/elnet_path/base.hpp L266-272: solo m==1, salta ju==0/vp<=0, alm0=max|g|/vp/max(beta,1e-3)","m0_big":"misma L264: m==0 alm=big=9.9e35 (glmnet.control.R L48)","free_path":"elnet_point/base.hpp L175-183 IRLS + L150-164 WLS-CD; update_beta internal/base.hpp L50-68 (vp=0 -> sin shrinkage); update_intercept L72-86","construct_null":"elnet_point/internal/binomial_base.hpp L308-382: solo intercepto nulo, thr=thresh*dev0 L376","convergence":"elnet_point/internal/base.hpp L275-276: has_converged=dlx<thr; base.hpp L44-46 dlx=max(xv*d*d)","R_flow":"R/glmnet.R: Inf->exclude+pf=1, vp crudo a C++; lambda NULL->flmin+ulam dummy; fix.lam R/fix.lam.R L1-7","isd_intr":"driver/binomial.hpp L303 standardize_t::eval; construct usa intr (L330-332 binomial_base)"}}
rep["baseline_reproduced"]=base
rep["traces"]={"method":"caja-negra via API instalada (lambda=big/exacta, thresh t12); sin recompilar ni tocar instalacion","D1_big":{"lambda":[9.9e35],"a0":obs["big"]["a0"],"beta0":obs["big"]["beta0"],"npasses":30,"jerr":0,"lmax_recon_rel":6.86e-09,"class":"NRD"},"D2_exact":{"maxdiff_beta":obs["exact_maxdiff_beta"],"maxdiff_a0":obs["exact_maxdiff_a0"],"verdict":"bitwise path reproducible con lambda exacta","npasses":12602},"D3_t12":{"lam1":obs["t12_lam1"],"rel_vs_auto":5.5e-06,"K":73,"npasses":100001,"jerr":-74,"note":"no-convergencia en m=73; lam1 valido como referencia nueva"},"per_pass_trace":"BLOCKED: sin acceso a CD interno sin recompilar (dlx/beta por pasada no expuestos)"}
rep["H"]={"H1_norm":{"verdict":"REJECTED","why":"vp=pf*p/sum(pf) confirmada en fuente y controles; no explica 0.32-0.86"},"H2_free":{"verdict":"SUPPORTED_MECHANISM","why":"m=0 alm=big ejecuta CD libre; big/huge reconstruyen lam1 en NRD 6.9e-09"},"H3_grad":{"verdict":"SUPPORTED","why":"lam1 usa gradiente post-m0, no nulo (fuente L266-269 + reconstruccion)"},"H4_thresh":{"verdict":"SUPPORTED_RESIDUAL","why":"t12 mueve lam1 5.5e-06; residuo NRD finito coherente con CD truncado a thresh"},"H5_late":{"verdict":"REJECTED","why":"primera divergencia m=0; path con lambda exacta bitwise"}}
rep["evidence_levels"]={"OBSERVED_IN_SOURCE":["normalizacion","skip vp<=0/ju==0","m0 big","formula lam1","CD libre con vp=0","thresh*dev0","fix.lam"],"OBSERVED_AT_RUNTIME":["baseline 3 focos","D1 big NRD","D2 exact bitwise","D3 t12 + jerr -74"],"INFERRED":["residuo finito por CD truncado"],"NOT_DETERMINED":["traza por pasada del CD en m=0","valor cerrado a thresh=1e-7"]}
rep["limits_blocked"]=["traza interna por pasada (requiere recompilar; no hecho)","nuevas configs alpha/intercept/standardize/pesos","equivalencia global"]
rep["recommendation"]="Siguiente minimo: compilar copia aislada con solo-lectura de traza (dlx, beta libre, grad) o pedir dump de dev por lambda; NO abrir correctiva hasta valor exacto."
rep["artifacts_prefix"]="phase36_5_c20_"
(O/"phase36_5_c20_lambda_max_instrumentation.json").write_text(json.dumps(rep,indent=2),encoding="utf-8")
s=json.dumps(rep); assert json.loads(s)["production_files_modified"]==False
print("final ok len="+str(len(s)))
