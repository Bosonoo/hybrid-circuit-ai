"""PORTICO. Same masked speaker and address-free wording contrasts as SUBTEXT."""
from pathlib import Path
from unittest.mock import patch
import time,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import subtext_confirm as prior
import portico_fit as train
from portico_fit import (pin,sha,torch,read,save,setup,guard,place,load,fingerprint,ALL,source,data)
from subtext_confirm import (PHASES,v,PANELS,KEYS)


def readers(h,i):
    models={};marks={}
    for a in ALL:
        net,r=load(h,i,a)
        marks[a]=fingerprint(net.state_dict())
        assert marks[a]==r["rows"][-1]["writer"]
        models[a]=net
    return models,marks


def earlier(h,i,third):
    d=source.place(h,i)
    phases=PHASES[2:]if third else PHASES[:2]
    a,b=[read(d/(p+".json"))for p in phases]
    r=a["proof"]
    assert r==b["proof"]and a["stamp"]==pin(r)==b["stamp"]
    cfg=r["cfg"]
    assert cfg["seed"]==i and cfg["test"]==data.TEST and cfg["fit"]==pin(source.code())
    assert cfg["engine"]==str(torch.__version__)and cfg["code"]==sha(Path(prior.__file__))
    return r


def cfg(i,marks,ref):
    assert marks["local"]==ref["cfg"]["models"]["indirect"]
    assert marks["joint"]==marks["cut"]==marks["misplaced"]
    return dict(seed=i,source=pin(ref),models=marks,test=data.TEST,engine=str(torch.__version__),
              code=sha(Path(__file__)),fit=pin(train.code()))


def parity(tests,ref):
    for u,w in zip(tests,ref["tests"],strict=True):
        assert {k:v for k,v in u.items()if k!="y"}=={k:v for k,v in w.items()if k!="y"}
        assert u["y"]["local"]==w["y"]["indirect"]and set(u["y"])==set(ALL)


@torch.no_grad()
def run(h,i,phase):
    assert phase in PHASES
    rev=phase in PHASES[1::2]
    third=phase in PHASES[2:]
    t=time.monotonic()
    d=place(h,i)
    guard(h,t)
    nets,marks=readers(h,i)
    reference=earlier(h,i,third)
    info=cfg(i,marks,reference)
    with patch.multiple(prior,ALL=ALL,guard=guard):
        if third:
            tests=prior.independent(h,i,nets,rev,t)
        else:
            root,parent=prior.reference(h,i)
            results={}
            for p in v.order(PANELS,rev):
                for j in v.order(range(len(KEYS[p])),rev):
                    view,z=prior.observe(root,parent,p,j)
                    y=prior.replies(nets,view,rev)
                    results[p,j]=dict(panel=p,index=j,text=z["text"],signals=z["signals"],y=y)
                guard(h,t)
            tests=[results[p,j]for p in PANELS for j in range(len(KEYS[p]))]
    parity(tests,reference)
    assert all(fingerprint(m.state_dict())==marks[k]for k,m in nets.items())
    proof=dict(cfg=info,tests=tests)
    if rev:assert read(d/(PHASES[PHASES.index(phase)-1]+".json"))["proof"]==proof
    dest=d/(phase+".json")
    if not dest.exists():save(dest,dict(proof=proof,stamp=pin(proof),ms=round(1000*(time.monotonic()-t))))
    r=read(dest)
    assert r["proof"]==proof and r["stamp"]==pin(proof)
    guard(h,t)
    print("PORTICO",i,phase,r["stamp"],r["ms"],flush=True)


if __name__=="__main__":
    setup()
    for s in sys.argv[3:]:run(Path(sys.argv[1]),int(s),sys.argv[2])
