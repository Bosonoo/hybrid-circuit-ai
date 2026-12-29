"""PITLIGHT. Frozen command trials first, all fitted readers on the same sealed observations second."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import duologue_confirm as prior
import pitlight_fit as train
from duologue_confirm import PANELS,KEYS,choice,v
from pitlight_fit import (original,setup,load,place,read,save,pin,sha,guard,torch,ARMS,ALL,FROZEN,
                        fingerprint)

PHASES=("frozen","again","confirm","reverse")


def readers(h,i,labels):
    nets={};marks={}
    for a in labels:
        m,r=load(h,i,a)
        sig=fingerprint(m.state_dict())
        assert r["rows"][-1]["model"]==sig
        nets[a]=m
        marks[a]=sig
    return nets,marks


def cfg(i,h,parent,marks):
    return dict(seed=i,origin=parent["hash"],code=sha(Path(__file__)),source=pin(train.code()),
         tested=sha(Path(prior.__file__)),engine=str(torch.__version__),
         calibration=read(place(h,i)/"calibrated.json")["stamp"],models=marks)


def frozen(h,i):
    d=place(h,i)
    x,y=[read(d/(name+".json"))for name in PHASES[:2]]
    proof=x["proof"]
    assert proof==y["proof"]and pin(proof)==x["stamp"]==y["stamp"]
    return proof


def no_open(order):
    for m in ("fixed","constant"):
        for u,votes in zip(order["equal"],order[m],strict=True):
            for r,s in zip(u,votes,strict=True):
                assert r[0]==s[0]or s[0]==1


@torch.no_grad()
def run(h,i,phase):
    assert phase in PHASES
    t=time.monotonic()
    d=place(h,i)
    guard(h,t)
    rev=phase in ("again","reverse")
    base=phase in PHASES[:2]
    labels=FROZEN if base else ALL
    saved={}if base else {(r["panel"],r["index"]):r["y"]for r in frozen(h,i)["tests"]}
    root,parent=prior.reference(h,i)
    nets,marks=readers(h,i,labels)
    conf=cfg(i,h,parent,marks)
    values={}
    for p in v.order(PANELS,rev):
        for j in v.order(range(len(KEYS[p])),rev):
            features,record=prior.observe(root,parent,p,j)
            y={}
            for a in v.order(labels,rev):
                u={}
                for n in v.order(range(4),rev):
                    x,active=features[n]
                    u[n]=choice(nets[a],(x,None,active))
                y[a]=[u[n]for n in range(4)]
            no_open(y)
            if not base:assert all(y[a]==saved[p,j][a]for a in FROZEN)
            values[p,j]=dict(panel=p,index=j,text=record["text"],signals=record["signals"],y=y)
        guard(h,t)
    assert all(fingerprint(nets[a].state_dict())==marks[a]for a in labels)
    proof=dict(cfg=conf,tests=[values[p,j]for p in PANELS for j in range(len(KEYS[p]))])
    if rev:assert read(d/(PHASES[PHASES.index(phase)-1]+".json"))["proof"]==proof
    f=d/(phase+".json")
    if not f.exists():save(f,dict(proof=proof,stamp=pin(proof),ms=round((time.monotonic()-t)*1000)))
    z=read(f)
    assert z["proof"]==proof and z["stamp"]==pin(proof)
    print("PITLIGHT",i,phase,z["stamp"],z["ms"],flush=True)


if __name__=="__main__":
    setup()
    for a in sys.argv[4:]:run(Path(sys.argv[1]),int(a),sys.argv[3])
