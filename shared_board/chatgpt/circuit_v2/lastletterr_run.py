"""LASTLETTERR. Train a contact once. Replay from private coefficients without fitting."""
from pathlib import Path
import sys
import time
from collections import defaultdict
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import lastletter_run as old
from lastletter_run import study,digest,read,keep
import lastletterr_exam as exam
from lastletterr_exam import cell

LOCK="cb5c903fe8e54c4ea7b30d39047d55a6e2b07ca0553d74d5cb1672ea8b4691a9"
FILES=(*old.FILES,"lastletterr_cell","lastletterr_exam","lastletterr_run")


def folder(h,i,k):
    return h/("v2lastletterrb"+k+str(i))


def config(h,i,k,get=read):
    p=old.folder(h,i,k)
    info=get(p/"settings.json")
    assert info==dict(old.config(h,i,k,get),software=info["software"])
    assert get(p/"restart.json")==old.verify(p,get(p/"result.json"))
    return dict(reader=k,seed=i,lock=LOCK,prior=digest(p/"restart.json"),base=digest(p/"settings.json"),
           salt=cell.SALT,cost=cell.control.PENALTY,ridge=cell.control.RIDGE,arms=list(cell.RULES),
           panels=list(cell.VENUES),code={k:digest(Path(__file__).with_name(k+".py")) for k in FILES},
           software=str(torch.__version__))


def verify(p,result):
    assert result["setup"]==digest(p/"settings.json") and result["fit"]==digest(p/"fit.json")
    data=result["data"]
    assert {k:len(v) for k,v in data.items()}==dict(totals=360,evidence=10240)
    assert result["decision"]==exam.verdict(data["totals"])
    keyed=defaultdict(list)
    for r in data["evidence"]:
        keyed[r["panel"],r["probe"]].append(r)
    assert len(keyed)==40
    for v in data["totals"]:
        rows=keyed[v["panel"],v["probe"]]
        assert [t["j"] for t in rows]==list(range(256))
        arm=v["rule"]
        if arm+"_hit" not in rows[0]:
            continue
        assert v["hits"]==sum(r[arm+"_hit"].bit_count() for r in rows)
        assert v["calls"]==sum(r[arm+"_calls"].bit_count() for r in rows)
        assert v["stale"]==sum(bool(r[arm+"_calls"]&2) for r in rows[1::2])
        assert v["original"]==sum(r[arm+"_hit"]&1 for r in rows)
    return dict(record=digest(p/"result.json"),n=len(data["evidence"]))


@torch.inference_mode()
def run(h,i,k,phase):
    assert not sys.flags.optimize and sys.flags.isolated and phase in ("first","again")
    assert cell.lock()==LOCK
    study.old.old.configure()
    p=folder(h,i,k)
    tic=time.monotonic()
    p.mkdir(exist_ok=True)
    stamp=keep(p/"settings.json",config(h,i,k))
    net,fit=study.source(h,i,k,"matched")
    head,_=study.inputs(h,i,k)
    base={"joint":torch.tensor(fit["weights"]["joint"],dtype=torch.float64)}
    path=p/"fit.json"
    if phase=="first":
        contacts,info=cell.teach(net,head,i)
        keep(path,dict(setup=stamp,weights={k:v.tolist() for k,v in contacts.items()},**info))
    else:
        assert (p/"result.json").exists()
    trained=read(path)
    assert trained["setup"]==stamp and set(trained["weights"])==set(cell.LEARN)
    w={k:torch.tensor(v,dtype=torch.float64) for k,v in trained["weights"].items()}
    assert all(v.shape==(30,) and torch.isfinite(v).all() for v in w.values())
    reference={(r["panel"],r["probe"],r["rule"]):r for r in
                   read(old.folder(h,i,k)/"result.json")["data"]["totals"]}
    data=defaultdict(list)
    for name in cell.VENUES if phase=="first" else cell.VENUES[::-1]:
        exam.study(data,name,net,head,w,base,reference,phase=="again")
    for rows in data.values():
        rows.sort(key=lambda r:tuple(r.get(k,"") for k in ("panel","probe","rule","j")))
    result=dict(setup=stamp,data=dict(data),fit=digest(path),decision=exam.verdict(data["totals"]))
    keep(p/"result.json",result)
    proof=verify(p,result)
    if phase=="again":
        keep(p/"restart.json",proof)
    if not (p/(phase+".json")).exists():
        keep(p/(phase+".json"),dict(**proof,seconds=time.monotonic()-tic))
    print(i,k,phase,result["decision"])


if __name__=="__main__":
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4])
