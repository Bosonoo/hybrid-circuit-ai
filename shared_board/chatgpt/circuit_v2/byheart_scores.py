"""BYHEART. Restore the prior page experiment and compare decisions on archived alternatives."""
import sys
from collections import defaultdict
from pathlib import Path
from hashlib import sha256
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import byheart_cell as cell
import byheart_measure as measure
import marginalia_run as old
import report
from autograph_cases import signature,PARENTS,FRESH,MODES
H=report.DATA


def read(p):
    return report.read(p.relative_to(H))


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def weights(x):
    return {k:w.tolist() for k,w in x.items()}


def replay(t,actor,i,wires):
    p=old.folder(H,actor,i)
    q=old.prior(H,actor,i)
    config=read(p/"settings.json")
    assert old.design(H,actor,i)==config
    check=read(p/"restart.json")
    assert check["source"]==digest(p/"result.json") and check["repeated"]==36
    assert read(q/"restart.json")["result"]==digest(q/"result.json")
    ref=read(p/"fit.json")
    tag=dict(arm=actor,seed=i)
    oldfit=None
    for phase,groups in (("practice",MODES),("test",FRESH)):
        restored=[]
        archive=[]
        for panel in groups:
            info=read(p/(panel+".json"))
            assert info["panel"]==panel and info["model"]==signature(oldfit)
            assert info["config"]==signature(config)
            parent=read(q/(panel+".json"))
            assert parent["proof"]==digest(q/(panel+".private"))
            assert config["views"][panel]==digest(q/(panel+".json"))
            base=old.collect(p,H,actor,i,panel,info)
            archive.extend(base)
            inputs=read(q/(panel+".private"))
            outputs=read(p/(panel+".private"))
            raw=measure.details(panel,inputs,outputs,base,wires)
            restored.extend(raw)
            for r in raw:
                t["observations"].append(dict(**tag,phase=phase,**{k:r[k] for k in
                      ("panel","event","j","draw","sim","noise","exchanged","zero","level","proof",
                       "direct","own","other","blank","helpful","costly","evidence",*cell.FIELDS)}))
            t["verified"].append(dict(**tag,panel=panel,phase=phase,source=digest(p/(panel+".json")),
                   outputs=info["words"],opening=parent["proof"],original=info["records"],
                   states=signature([r["proof"] for r in raw]),new_readouts=signature(
                        [[r[k] for k in ("sim","noise","exchanged")] for r in raw])))
        if phase=="practice":
            assert ref==old.course(p,archive,i)
            oldfit=ref["weights"]
            w=measure.heads(restored)
            assert np.allclose(w["previous"],oldfit["learned"],atol=1.e-8,rtol=0)
            for method,v in w.items():
                t["learned"].extend(dict(**tag,method=method,idx=j,weight=float(x)) for j,x in enumerate(v))
        else:
            assert read(p/"result.json")==old.confirmed(p,archive,oldfit,i)
            decisions=measure.result(restored,w)
    s=decisions["totals"]
    assert s["previous"]["all"]["utility10"]==read(p/"result.json")["decision"]["learned_tenths"]
    t["actors"].append(dict(**tag,body=config["model"],prior=check["source"],
        practice=ref["training"],coefficients=signature(weights(w)),outcomes=signature(decisions["choices"]),
        seed_codes=cell.SEED,retention=cell.K,width=cell.WIDTH,cost=cell.COST,ridge=cell.RIDGE,
        **{"slot_"+str(n):sha256(signs.astype("<i1").tobytes()).hexdigest() for n,signs in enumerate(wires)},
        **{"source_"+name:digest(Path(__file__).with_name(name+".py")) for name in
            ("byheart_cell","byheart_measure","byheart_scores","marginalia_measure","marginalia_run")}))
    t["decisions"].append(dict(**tag,**decisions["decision"],**{"rank_"+k:v for k,v in decisions["concordance"].items()}))
    t["choices"].extend(dict(**tag,**r) for r in decisions["choices"])
    for k,groups in s.items():
        t["events"].extend(dict(**tag,method=k,group=g,**r) for g,r in groups.items())
    print(actor,i,decisions["decision"],decisions["concordance"],flush=True)


def emit():
    t=defaultdict(list)
    wires=cell.tables()
    for i in (1,2,3):
        for a in PARENTS:
            replay(t,a,i,wires)
    assert len(t["choices"])==9*7*336 and len(t["observations"])==9*672
    output={}
    for k,rows in t.items():
        for n in range(0,len(rows),1500):
            name="byheart_"+k+"_%02d.csv"%(1+n//1500)
            report.output(name,rows[n:n+1500])
            f=report.HERE/"metrics"/name
            assert f.stat().st_size<950000
            output[name]=digest(f)
    print("BYHEART",len(output),signature(output))


if __name__=="__main__":
    emit()
