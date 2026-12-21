"""Public numeric PROVENANCE receipts, including unfinished tasks. No saved text or weights."""
from pathlib import Path
from collections import defaultdict
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import provenance_run as trial
import provenance_checked as reviewed
import report
from provenance_cases import signature,MODES,FRESH,PARENTS
from provenance_cell import BASE,FEATURES


def evidence(t,h,a,i,take):
    p=trial.folder(h,a,i)
    if not (p/"settings.json").is_file():
        return
    tag=dict(arm=a,seed=i)
    cfg=take(p/"settings.json")
    assert cfg==trial.design(h,a,i)
    t["inputs"].append(dict(**tag,**{k:v for k,v in cfg.items() if k not in
            ("code","revision","actor","seed","panels")},settings=trial.digest(p/"settings.json"),
            **{"code_"+k:v for k,v in cfg["code"].items()},
            **{"optics_"+k:v for k,v in cfg["revision"].items()}))
    practice=[]
    for panel in MODES+FRESH:
        f=p/(panel+".json")
        if not f.exists():
            continue
        meta=take(f)
        values=trial.retrieve(h,a,i,panel,p,cfg,take)
        assert len(values)==192
        t["panels"].append(dict(**tag,panel=panel,practice=int(panel in MODES),n=len(values),
             seconds=meta["seconds"],raw=meta["raw"],values=meta["items"],saved=len(meta["saved"]),
             snapshot=signature(meta["saved"]),source=trial.digest(f)))
        if panel in MODES:
            practice.extend(values)
            for (v,d,k,b,j),x,r in values:
                t["course"].append(dict(**tag,panel=v,draw=d,frame=k,side=b,j=j,
                   same_spelling=r["collision"],**{field:r[field] for field in ("valid","distinct","ack","aside","prepared",
                        "direct","own","other","blank","follows","advantage","proof","signal","light")},
                   **dict(zip(FEATURES,x[:BASE],strict=True))))
    if not (p/"fit.json").exists():
        return
    reg=take(p/"fit.json")
    assert reg==trial.training(p,practice,i)
    for k,w in reg["weights"].items():
        norm=lambda z:sum(x*x for x in z)**.5
        t["contacts"].append(dict(**tag,read=k,rows=reg["m"],gains=reg["positive"],
            losses=reg["negative"],terms=len(w),penalty=reg["penalty"],cost=reg["costs"],
            criterion=signature(w),short_norm=norm(w[:BASE]),extra_norm=norm(w[BASE:-1]),
            changed=reg["changes"],permutation=reg["permutation"],receipt=reg["receipt"],
            source=trial.digest(p/"fit.json")))
    if not (p/"result.json").exists():
        return
    result,details,_=reviewed.verification(h,a,i,p,take)
    assert result==take(p/"result.json")
    replay=int((p/"restart.json").is_file())
    if replay:
        assert trial.replay(p)==take(p/"restart.json")
    for k,records in details.items():
        t[k].extend(dict(**tag,**r) for r in records)
    t["decision"].append(dict(**tag,restart=replay,adapter=result["adapter"],proof=result["score"],n=result["entries"],
        **result["decision"],source=trial.digest(p/"result.json")))


def emit():
    torch.set_num_threads(1)
    t=defaultdict(list)
    for i in (1,2,3):
        for a in PARENTS:
            evidence(t,report.DATA,a,i,lambda p:report.read(p.relative_to(report.DATA)))
    for key,rows in t.items():
        size={"course":1100,"cases":430,"matched":2400}.get(key,950)
        for n in range(0,len(rows),size):
            report.output("provenance_"+key+"_%02d.csv"%(1+n//size),rows[n:n+size])
    print("PROVENANCE",len(t["inputs"]),len(t["cases"]),len(t["matched"]),len(t["decision"]))


if __name__=="__main__":
    emit()
