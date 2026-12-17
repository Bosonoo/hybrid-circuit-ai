"""R3GALLERY. Recompute hits and quiet periods without loading weights."""
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from gallery_exam import (CODE,OUT,TAGS,ASK,STILL,TOP,COAST,LOOKS,NUMBERS,VIEWS,START,
                          STATE,make_case,gallery,ordered,axis,fingerprint)
from gallery_core import REPLIES,REPORT,sentence
from find_cell import load
from canvas_report import write


def grade(data,w,page,i):
    assert data["source"]==fingerprint((page.pixels[i:i+1],))
    y=torch.tensor(data["guess"])
    conversation=(torch.equal(y[:,3:],w.targets[i,:8,2:]) and y[:,0].eq(REPORT).all()
                  and data["changes"]==w.permanent[i,[0,1,0]].tolist())
    assert y.shape==(8,12) and len(data["looks"])==LOOKS
    k=int(w.targets[i,7,1])
    count=int(page.count[i,k])
    xy=page.places[i,k]
    off=int(axis(xy[None]))*2
    status=data["initial"]
    seq=data["outcomes"]
    assert (status==ASK)==bool(data["pre"])
    if status==ASK:
        assert data["replay"]==seq[0]["key"]
        assert [r["answer"] for r in seq]==data["choices"] and len(seq)==2
    else:
        assert len(seq)==1 and seq[0]["answer"] is None
    passed=True
    for q in seq:
        enabled=q["chosen"]>=TOP
        assert len(q["motion"])==COAST*enabled
        trail=torch.tensor(q["trail"])
        hand=torch.tensor(q["hand"])
        assert torch.equal(trail[0],page.start[i]) and torch.equal(trail[-1],hand)
        assert torch.allclose(trail.diff(dim=0).norm(dim=-1),torch.tensor(q["motion"]),atol=2.e-5)
        right=status==STILL and not enabled
        if count==1:
            right=status>=TOP and enabled and (hand-xy[0]).norm().item()<1.
        if count==2:
            right=False
            if status==ASK:
                j=REPLIES.index(q["answer"])
                p=ordered(xy[None])[0,j%2]
                right=j//2==off//2 and enabled and (hand-p).norm().item()<1.
        right=right and sum(q["motion"][-5:])==0
        assert bool(right)==q["grade"]["action"] and count==q["grade"]["count"]
        assert bool(conversation)==q["grade"]["dialogue"]
        assert bool(right and conversation)==q["grade"]["passed"]
        passed=passed and right and conversation
    return count,int(passed),int(bool(conversation)),int(status==ASK),int(status>=TOP)


def report():
    docs={tag:load(OUT/CODE/(tag+"_test.json")) for tag in TAGS}
    rows=[]
    for tag,doc in docs.items():
        assert doc["tag"]==tag and doc["bytes"]==STATE
        assert doc["parent"]==load(OUT/"R3FIND"/(tag+"_all_fit.json"))["model"]
        assert len(doc["visits"])==2*len(NUMBERS)
    for number in NUMBERS:
        salt=START+37*number
        w=make_case(salt)[0].w
        for theme in VIEWS:
            pages=[gallery(w,salt,theme,j) for j in range(3)]
            for tag,doc in docs.items():
                for i in range(2):
                    obs=doc["visits"][number*2+i]
                    assert obs["command"]==sentence(w.events.tokens[i,10])
                    assert obs["number"]==number and int(obs["keep"])==i
                    assert len({v["reset"] for v in obs["views"]})==1
                    for mode in ("all","old"):
                        views=[v for v in obs["views"] if v["theme"]==theme and v["mode"]==mode]
                        assert [v["turn"] for v in views]==[0,1,2]
                        checks=[grade(v,w,p,i) for v,p in zip(views,pages,strict=True)]
                        z,o,t=sorted(checks)
                        assert [z[0],o[0],t[0]]==[0,1,2]
                        rows.append(dict(model=tag[0]+mode,seed=int(tag[-1]),number=number,style=theme,
                             keep=i,dialogue=z[2],none=z[1],one=o[1],two=t[1],question=t[3],
                             early=t[4],replays=sum(q[3] for q in checks),complete=z[1]*o[1]*t[1]))
        print("set",number,flush=True)
    write(OUT/CODE/"per_panel.csv",rows)
    report=[]
    for tag in TAGS:
        for theme in VIEWS:
            for mode in ("all","old"):
                parts=[v for v in rows if v["model"]==tag[0]+mode and v["seed"]==int(tag[-1]) and v["style"]==theme]
                n=sum(v["complete"] for v in parts)
                both=sum(all(v["complete"] for v in parts if v["number"]==j) for j in NUMBERS)
                early=sum(v["early"] for v in parts)
                report.append(dict(model=tag[0]+mode,seed=int(tag[-1]),style=theme,complete=n,both=both,early=early,
                              passed=int(n>=21 and both>=10 and early<=1)))
    write(OUT/CODE/"decisions.csv",report)


if __name__=="__main__":
    torch.set_num_threads(1)
    report()
