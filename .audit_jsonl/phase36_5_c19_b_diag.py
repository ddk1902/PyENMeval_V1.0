# C19-B diag parte 2: bucle 22 casos + sondas (solo lectura)
import sys
sys.path.insert(0, r"C:/Users/gomez/PyENMeval_V1.0")
sys.path.insert(0, r"C:/Users/gomez/PyENMeval_V1.0/.audit_jsonl")
from phase36_5_c19_a_diag import *
prod={f:sha256(ROOT/f) for f in PROD}
head=subprocess.run(["git","rev-parse","HEAD"],cwd=str(ROOT),capture_output=True,text=True).stdout.strip()
st=subprocess.run(["git","status","--porcelain","--","pyenmeval","tests",".audit_jsonl","utils"],cwd=str(ROOT),capture_output=True,text=True).stdout.strip()
c17c=json.loads((O/"_c17_compare.json").read_text(encoding="utf-8"))
defs={"H":(F/"H_mm.csv",F/"H_p.csv",F/"H_w.csv",["A","B","C","D","E","Dpos","Epos"]),"C15":(O/"_c15_X.csv",O/"_c15_y.csv",O/"_c15_w.csv",["A","B","C","D","E","Dpos","Epos"]),"SYN":(O/"_c17_SYN_X.csv",O/"_c17_SYN_y.csv",O/"_c17_SYN_w.csv",["A","B","C","D","E","E2","Dpos","Epos"])}
rows=[]; lc={}; gc={}
for ds,(px,py_,pw,tags) in defs.items():
    X=loadm(px); y=loadv(py_); w=loadv(pw); n,p=X.shape
    fl=0.01 if n<p else 1e-4; wn=w/w.sum()
    std=M.weighted_standardize(X,wn,intr=True,isd=False)
    null=M.compute_null_state(std.Xs,y,wn,has_intercept=True)
    for tag in tags:
        pf=loadv(O/f"_c17_{ds}_pf_{tag}.csv"); lamR=loadv(O/f"_c17_R_{ds}_{tag}_auto_lambda.csv")
        lsha=sha256(O/f"_c17_R_{ds}_{tag}_auto_lambda.csv")
        rsha=c17c["datasets"][ds]["cases"][tag]["R_reference"]["lambda_csv_sha256"]
        vp=M.normalize_penalty_factors(pf,p)
        pyl=M.compute_lambda_max(null.grad,vp,std.ju,alpha=1.0)
        rel=abs(pyl-lamR[0])/abs(lamR[0]); c=cls(rel); lc[c]=lc.get(c,0)+1
        seq=M.make_lambda_sequence(pyl,100,fl); Kc=min(lamR.size,100)
        pr=np.abs(seq[:Kc]-lamR[:Kc])/np.abs(lamR[:Kc])
        bad=np.flatnonzero(pr>1e-12); fm=int(bad[0]) if bad.size else None
        gl="DIVERGENT_AT_LAMBDA_MAX" if fm==0 else ("MATCH_TOTAL" if fm is None and lamR.size==100 else ("PREFIX_MATCH_R_EARLY_STOP" if fm is None else "GRID_CONSTRUCTION_DIVERGENCE"))
        gc[gl]=gc.get(gl,0)+1
        fi=[int(i) for i in np.flatnonzero(pf==0)]; vpa=pf*p/pf.sum()
        bf,a0f,muf,nit=free_newton(X,y,wn,fi)
        gf=np.abs(X.T@(wn*(y-muf))); m=vpa>0
        HF=float(np.max(gf[m]/vpa[m])) if len(fi) else pyl
        rf=abs(HF-lamR[0])/abs(lamR[0])
        hp=O/f"_c17_R_{ds}_{tag}_huge_beta.csv"; ap=O/f"_c17_R_{ds}_{tag}_huge_a0.csv"
        HFG=None; rg=None
        if hp.exists():
            bh=loadm(hp)[0]; a0h=float(loadv(ap)[0]); muh=sig(a0h+X@bh)
            gh=np.abs(X.T@(wn*(y-muh))); HFG=float(np.max(gh[m]/vpa[m])); rg=abs(HFG-lamR[0])/abs(lamR[0])
        tp=O/f"_c17_R_{ds}_{tag}_t12_lambda.csv"; rt=None
        if tp.exists(): rt=abs(float(loadv(tp)[0])-lamR[0])/abs(lamR[0])
        rows.append({"case":f"{ds}/{tag}","n_zero":int((pf==0).sum()),"py_lmax":pyl,"R_lmax":float(lamR[0]),"rel_null":float(rel),"class_null":c,"first_div_m":fm,"grid_class":gl,"H_FREE":HF,"rel_free":float(rf),"class_free":cls(rf),"H_FREE_GLMNET":HFG,"rel_free_glmnet":rg,"class_free_glmnet":(cls(rg) if rg is not None else "NOT_DETERMINED"),"rel_t12":rt,"sha_ok":bool(lsha==rsha),"sha":lsha,"K_R":int(lamR.size),"nit":nit})
X0=loadm(O/"_c17_SYN_X.csv"); y0=loadv(O/"_c17_SYN_y.csv"); w0=loadv(O/"_c17_SYN_w.csv"); lr=loadv(O/"_c17_R_SYN_A_auto_lambda.csv")
s=M.GlmnetL1CD(alpha=1.0,thresh=1e-7,standardize=False,intercept=True,max_passes=100000,pmin=1e-16); s.fit(X0,y0,lr,sample_weight=w0)
rc=np.array([r.lam for r in s.lambda_records_])
exp={"bitwise":bool(np.array_equal(rc,lr)),"n":int(lr.size)}
rg2=loadv(F/"H_reg.csv"); pr2=loadv(F/"H_p.csv"); gr=np.atleast_1d(np.loadtxt(str(F/"H_lambda.csv"),delimiter=",")); gd=M.make_maxnet_lambda_grid(rg2,pr2)
mxg={"bit_exact":bool(np.array_equal(gd,gr)),"max_rel":float(np.max(np.abs(gd-gr)/np.abs(gr)))}
with np.errstate(invalid="ignore"):
    try: vi=M.normalize_penalty_factors(np.array([np.inf,1.,1.,1.]),4); infp={"nan":int(np.sum(np.isnan(vi))),"raised":None}
    except Exception as e: infp={"raised":repr(e)}
try: M.GlmnetL1CD().fit(X0[:10],y0[:10],None,sample_weight=w0[:10]); nonp={"raised":None}
except Exception as e: nonp={"raised":repr(e)}
(O/"phase36_5_c19_diag_raw.json").write_text(json.dumps({"lmax_counts":lc,"grid_counts":gc,"rows":rows,"explicit":exp,"maxnet_grid":mxg,"inf":infp,"none":nonp,"prod":prod,"head":head,"status":st},indent=2),encoding="utf-8")
print(json.dumps({"lmax_counts":lc,"grid_counts":gc,"explicit":exp,"maxnet_grid":mxg,"inf":infp,"none":nonp},indent=1))
for r in rows:
    if r["class_null"]=="DIVERGENT": print(r["case"],"null=%.4g free=%.4g fglm=%s t12=%s"%(r["rel_null"],r["rel_free"],str(r["rel_free_glmnet"]),str(r["rel_t12"])))
