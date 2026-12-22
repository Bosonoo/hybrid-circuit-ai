"""NEARLINER. Frozen display transfer to earlier drafts. No whole-visit credit."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import nearliner_run as study
from nearliner_run import frozen,cell,task,read,keep,digest,body,observe


def folder(h,a,i):
    return h/("v2nearlinerdraft"+a+str(i))


def config(h,a,i,load=read):
    original=frozen.old_folder(h,a,i)
    cfg=load(original/"settings.json")
    assert frozen.condition(h,a,i,load)==dict(cfg,torch=str(torch.__version__))
    k=cfg["fit"]
    home=study.folder(h,i,k)
    results=load(home/"result.json")
    assert load(home/"restart.json")==study.verify(home,load(home/"fit.json"),results)
    assert load(original/"restart.json")==dict(result=digest(original/"result.json"),rows=36)
    return dict(writer=a,seed=i,model=k,seal=study.LOCK,verified=digest(home/"restart.json"),
         source=digest(original/"restart.json"),file=digest(Path(__file__)),torch=str(torch.__version__))


@torch.inference_mode()
def run(h,a,i,stage):
    assert sys.flags.isolated and not sys.flags.optimize and stage in ("test","repeat")
    frozen.old.old.configure()
    original=frozen.old_folder(h,a,i)
    p=folder(h,a,i)
    p.mkdir(exist_ok=True)
    spec=config(h,a,i)
    seal=keep(p/"settings.json",spec)
    old=read(original/"result.json")["rows"]
    k=spec["model"]
    fit=read(study.folder(h,i,k)/"fit.json")
    weights={m:torch.tensor(u["contact"]) for m,u in fit["heads"].items()}
    net=frozen.old.restore(h,i,k)
    docs=frozen.pages(h,a,i)
    again=stage=="repeat"
    records=[]
    for j,d in (reversed(docs) if again else docs):
        t,w,valid,proof=docs[j,d]
        x,y=observe([t])
        target=study.labels([(t,w)])
        for arm in cell.ARMS:
            z=weights.get(arm)
            val=cell.display(net,x,y,arm,z)
            correct=int(bool(valid and study.check(val,target)[0]))
            text=body.letters(val[0].numpy())
            assert correct==int(bool(valid and text==w))
            if arm in cell.BASE:
                cap={"old":16,"three":3,"first":1}[arm]
                before,=[r for r in old if r["j"]==j and r["draw"]==d and r["control"]=="same" and r["cap"]==cap]
                assert correct==before["correct"] and valid==before["valid"]
            weights_now=cell.project(net,x,arm,z)[0]
            records.append(dict(j=j,draw=d,source=proof,method=arm,valid=valid,hit=correct,
              primary=float(weights_now[0]),winner=int(weights_now.argmax()),survives=int(bool(text and text!="?"))))
    records.sort(key=lambda r:(r["j"],r["draw"],r["method"]))
    receipt=dict(setup=seal,rows=records)
    if again:
        assert read(p/"result.json")==receipt
    token=keep(p/"result.json",receipt)
    if again:
        keep(p/"restart.json",dict(result=token,records=len(records)))
    print(a,i,stage,*(sum(x["hit"] for x in records if x["method"]==mode) for mode in cell.ARMS))


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4])
