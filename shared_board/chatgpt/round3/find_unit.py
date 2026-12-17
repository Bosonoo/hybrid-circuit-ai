"""R3FIND. Check label isolation, both replies and rejection of a tied answer."""
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from find_cell import head,axis,pair,STILL,ASK,TOP,NEXT,STATE,numeric,prepare
from find_fit import alternatives
from find_world import make_case,train_scene,ordered,gallery
from find_report import score


def check():
    n=16
    d,_,_=make_case(3491,n)
    w=d.w
    t=w.targets
    ids=torch.arange(n)
    words=torch.cat((t[:,:,:1],torch.zeros_like(t[:,:,:1]),t[:,:,1:]),2)
    raw=dict(words=words.tolist(),change=w.permanent[:,[0,1,0]].tolist())
    pages=[]
    trials=[]
    for j in range(3):
        g=gallery(w,3847,"mixed",j)
        h=gallery(w._replace(targets=t.roll(1,0)),3847,"mixed",j)
        assert g.proof()==h.proof()
        count=g.count[ids,t[:,7,1]]
        xy=g.places[ids,t[:,7,1]]
        def make(code,end):
            return dict(code=code.tolist(),end=end.tolist(),moved=code.ge(TOP).float().tolist(),last=[0]*n)
        ready=make(torch.tensor([STILL,TOP,ASK])[count],xy[:,0])
        after=[make(torch.full_like(count,TOP+i),v) for i,v in enumerate(ordered(xy).unbind(1))]
        trials.append(dict(peaks=xy.tolist(),arms={"all":dict(ready=ready,after=after)}))
        pages.append(g)
    good=score(raw,w,trials,pages,"all")
    assert good["complete"]==good["two"]==100. and good["passed"]
    for q in trials:
        pre=q["arms"]["all"]["ready"]
        pre["moved"]=[float(c==ASK) for c in pre["code"]]
    assert score(raw,w,trials,pages,"all")["two"]==0.
    m=prepare("CPE1")
    st=m.initial(n)
    assert sum(v[0].numel()*v.element_size() for v in numeric(st))==STATE
    xy=ordered(xy)
    best=torch.cat((torch.ones(n,2),xy[:,1],torch.ones(n,2)),1)
    st=st._replace(aim=xy[:,0],best=best)
    x,y=alternatives(st,g.start,xy,torch.full((n,),2))
    assert x.shape==(n*3,8) and y.sum(0).int().tolist()==[0,n,n,n]
    for fam in "CG":
        assert head(fam)(x).shape==(n*3,4)
    print("screen isolation, questions, both continuations, premature motion and outcome labels ok")


if __name__=="__main__":
    torch.set_num_threads(1)
    check()
