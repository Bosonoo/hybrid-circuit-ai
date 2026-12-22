"""PARENTHESISR. Train transparent comparisons, then replay in a separate process."""
import sys
from pathlib import Path
import time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import parenthesisr_exam as test
import parenthesis_run as frozen
from parenthesisr_exam import task,cell
from parenthesis_run import study,keep,read,digest

LOCK="7ea658e2700144a5c9b280f9131d1d592e072ade87da55400a261c1db6474fd1"
CODE=(*frozen.FILES,"parenthesisr_cases","parenthesisr_cell","parenthesisr_exam","parenthesisr_run")


def folder(h,i,k):
    return h/("v2parenthesisr"+k+str(i))


def config(h,i,k,get=read):
    p=frozen.folder(h,i,k)
    info=get(p/"settings.json")
    assert info==dict(frozen.config(h,i,k,get),software=info["software"])
    assert get(p/"restart.json")==frozen.verify(p,get(p/"result.json"))
    return dict(reader=k,seed=i,lock=LOCK,prior=digest(p/"restart.json"),input=digest(p/"settings.json"),
           model=digest(study.folder(h,i,k)/"matched.pt"),batch=task.BATCH,steps=task.STEPS,lr=task.RATE,
           clip=1.,optim="Adam",zero=-float(np.log(3.)/4),seed_data=task.SEED+1009*i,
           arms=list(task.ARMS),order=list(task.REPORT),panels=list(task.PANELS),
           code={k:digest(Path(__file__).with_name(k+".py")) for k in CODE},
           software=[str(torch.__version__),str(np.__version__)])


def name(arm):
    return "rows" if arm=="exchange" else arm


def restore(root,initial,arm,i):
    source=name(arm)
    state=read(root/(source+".json"))
    assert state["config"]==digest(root/"settings.json") and state["arm"]==source
    net=cell.build(initial,arm)
    if source!="frozen":
        path=root/(source+".pt")
        assert digest(path)==state["model"]
        net.load_state_dict(torch.load(path,map_location="cpu",weights_only=True),strict=True)
        assert len(state["trace"])==7 and state["trace"][-1]["updates"]==task.STEPS
    else:
        assert state["model"]==read(root/"settings.json")["model"]
    cell.check(initial,net)
    return net


def train(root,initial,arm,i):
    path=root/(arm+".json")
    if path.exists():
        restore(root,initial,arm,i)
        return
    stamp=digest(root/"settings.json")
    model=read(root/"settings.json")["model"]
    tic=time.monotonic()
    net=cell.build(initial,arm)
    trace=[]
    if arm!="frozen":
        net,trace=cell.fit(initial,net,i)
        private=path.with_suffix(".pt")
        if not private.exists():
            scratch=private.with_suffix(".pending")
            with scratch.open("xb") as f:
                torch.save(net.state_dict(),f)
            scratch.rename(private)
        model=digest(private)
        result=torch.load(private,weights_only=True,map_location="cpu")
        assert set(result)==set(net.state_dict())
        assert all(torch.equal(result[n],p) for n,p in net.state_dict().items())
    n=sum(p.numel() for p in net.parameters())
    extra=n-sum(p.numel() for p in initial.parameters())
    free=0 if arm=="frozen" else extra or sum(p.numel() for p in net.hold.parameters())
    keep(path,dict(arm=arm,config=stamp,model=model,seconds=time.monotonic()-tic,trace=trace,
                   size=n,extra=extra,trainable=free))


def verify(root,result):
    assert result["setup"]==digest(root/"settings.json")
    names=task.REPORT
    assert result["fit"]=={k:digest(root/(k+".json")) for k in task.ARMS}
    scores=result["outputs"]
    assert set(scores)==set(names) and result["decision"]==test.decision(scores)
    for a,v in scores.items():
        assert {k:len(w) for k,w in v.items()}==dict(
            conditions=116,changes=400,cases=2048,rates=456)
        assert all(np.isfinite(y) for w in v.values() for r in w for y in r.values() if type(y)==float)
        assert all(r["right"]==r["before"]+r["repairs"]-r["spoiled"] for r in v["changes"])
        for t in v["conditions"]:
            assert t["n"]==256 and 0<=2*t["pairs"]<=t["complete"]<=256
            if t["panel"]=="clear" and t["topic"]=="person" and t["step"] in (1,8,9):
                subset=[r for r in v["cases"] if all(t[k]==r[k] for k in ("step","commit","erased"))]
                assert [x["j"] for x in subset]==list(range(256))
                done=[r["hit"]==31 for r in subset]
                assert sum(done)==t["complete"] and sum(x and y for x,y in
                          zip(done[::2],done[1::2],strict=True))==t["pairs"]
    return dict(source=digest(root/"result.json"),fits=result["fit"],order=list(names))


def run(h,i,k,phase):
    assert sys.flags.isolated and not sys.flags.optimize and phase in ("fit","first","again")
    assert task.lock()==LOCK
    study.old.old.configure()
    torch.manual_seed(task.SEED+i)
    root=folder(h,i,k)
    root.mkdir(exist_ok=True)
    stamp=keep(root/"settings.json",config(h,i,k))
    initial,receipt=study.source(h,i,k,"matched")
    if phase=="fit":
        for arm in task.ARMS:
            train(root,initial,arm,i)
            print(i,k,arm,"ready",flush=True)
        return
    start=time.monotonic()
    fits={k:digest(root/(k+".json")) for k in task.ARMS}
    seen=[[(t["updates"],t["words"],t["lines"],t["exposure"]) for t in read(root/(a+".json"))["trace"]]
         for a in task.ARMS[1:]]
    assert seen[0]==seen[1]==seen[2] and seen[0][-1][0]==task.STEPS
    if phase=="again":
        assert (root/"result.json").exists()
    weights={"joint":torch.tensor(receipt["weights"]["joint"],dtype=torch.float64)}
    head,_=study.inputs(h,i,k)
    ref=read(frozen.folder(h,i,k)/"result.json")["data"]
    out={}
    with torch.inference_mode():
        for arm in task.REPORT if phase=="first" else task.REPORT[::-1]:
            net=restore(root,initial,arm,i)
            out[arm]=test.evaluate(net,head,weights,ref,phase=="again")
    result=dict(setup=stamp,fit=fits,outputs=out,decision=test.decision(out))
    keep(root/"result.json",result)
    proof=verify(root,result)
    if phase=="again":
        keep(root/"restart.json",proof)
    if not (root/(phase+".json")).exists():
        keep(root/(phase+".json"),dict(**proof,seconds=time.monotonic()-start))
    print(i,k,phase,[(r["arm"],r["one"],r["eight"],r["secondary"],r["passed"]) for r in result["decision"]])


if __name__=="__main__":
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4])
