"""LASTLETTER. Frozen outputs and signed replay verification. No model fitting."""
from collections import defaultdict
from pathlib import Path
import sys
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import parenthesis_run as prior
import lastletter_cell as cell
from parenthesis_run import study,digest,read,keep

LOCK="40c6ed447b811180987c3183b20d8b42a9257db37193565226cf64333793194a"
FILES=(*prior.FILES,"lastletter_cell","lastletter_run")


def folder(h,i,k):
    return h/("v2lastletter"+k+str(i))


def config(h,i,k,get=read):
    p=prior.folder(h,i,k)
    info=get(p/"settings.json")
    assert info==dict(prior.config(h,i,k,get),software=info["software"])
    assert get(p/"restart.json")==prior.verify(p,get(p/"result.json"))
    return dict(reader=k,seed=i,lock=LOCK,prior=digest(p/"restart.json"),base=digest(p/"settings.json"),
           salt=cell.SALT,cost=cell.control.PENALTY,arms=list(cell.RULES),panels=list(cell.PANELS),
           probes=list(cell.PROBES),code={k:digest(Path(__file__).with_name(k+".py")) for k in FILES},
           software=str(torch.__version__))


def verify(p,result):
    assert result["setup"]==digest(p/"settings.json")
    records=result["data"]
    assert result["decision"]==cell.decide(records)
    assert {k:len(rows) for k,rows in records.items()}==dict(checks=31,details=7936,totals=279)
    for r in records["checks"]:
        if r["probe"] in cell.LATE:
            assert r["old_flips"]==0
        pred=[s for s in records["details"] if (s["panel"],s["probe"])==(r["panel"],r["probe"])]
        assert [s["j"] for s in pred]==list(range(256))
        for name in ("first","weakest"):
            t,=[s for s in records["totals"] if (s["panel"],s["probe"],s["rule"])==
                      (r["panel"],r["probe"],name)]
            assert sum((s[name+"_hit"]&1) for s in pred)==t["original"]
            assert sum((s[name+"_calls"]&1) for s in pred)==t["origin_go"]
            assert sum(s[name+"_hit"].bit_count() for s in pred)==t["hits"]
            assert sum(s[name+"_calls"].bit_count() for s in pred)==t["calls"]
            assert sum(s[name+"_hit"]==q[name+"_hit"]==31 for s,q in
                     zip(pred[::2],pred[1::2],strict=True))==t["pairs"]
    return dict(record=digest(p/"result.json"),n=len(records["details"]))


@torch.inference_mode()
def run(h,i,k,phase):
    assert not sys.flags.optimize and sys.flags.isolated and phase in ("first","again")
    assert cell.lock()==LOCK
    study.old.old.configure()
    p=folder(h,i,k)
    tic=time.monotonic()
    p.mkdir(exist_ok=True)
    stamp=keep(p/"settings.json",config(h,i,k))
    if phase=="again":
        assert (p/"result.json").is_file()
    net,fit=study.source(h,i,k,"matched")
    head,_=study.inputs(h,i,k)
    weights={"joint":torch.tensor(fit["weights"]["joint"],dtype=torch.float64)}
    data=defaultdict(list)
    for name in cell.PANELS if phase=="first" else cell.PANELS[::-1]:
        cell.panel(data,net,head,weights,name,phase=="again")
    for rows in data.values():
        rows.sort(key=lambda r:tuple(r.get(k,"") for k in ("panel","probe","rule","j")))
    prior_data=read(prior.folder(h,i,k)/"result.json")["data"]
    for d in ("same","warm","new","aside"):
        t,=[r for r in data["totals"] if (r["panel"],r["rule"],r["probe"])==(d,"first","clean")]
        if d=="aside":
            ref,=[r for r in prior_data["trace"] if (r["panel"],r["topic"],r["step"])==("same","person",4)]
        else:
            ref,=[r for r in prior_data["zero"] if r["panel"]==d]
        assert t["hits"]==ref["answers"] and t["pairs"]==ref["pairs"]
    result=dict(setup=stamp,data=dict(data),decision=cell.decide(data))
    keep(p/"result.json",result)
    record=verify(p,result)
    if phase=="again":
        keep(p/"restart.json",record)
    if not (p/(phase+".json")).exists():
        keep(p/(phase+".json"),dict(**record,seconds=time.monotonic()-tic))
    print(k,i,phase,result["decision"])


if __name__=="__main__":
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4])
