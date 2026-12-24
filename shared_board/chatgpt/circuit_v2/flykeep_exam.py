"""FLYKEEP. Measure both possessions live. Store paired answers and failure counts only."""
from pathlib import Path
import sys,time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flykeep_run as r
from flykeep_run import init,c,d,lib,seal,read,vault

import flydual_exam as prior
from flydual_exam import proof,restore

def sources():
    return dict(train=r.code(),prior=prior.sources(),exam=seal(Path(__file__).read_bytes()))


def root(h,i,k,a):
    if a=="before":return r.place(h,i)/k/"before"
    return r.site(h,i,k,a)



@torch.no_grad()
def run(h,i,k,a,again):
    start=time.monotonic()
    pre=r.place(h,i)/"check.json"
    base=read(pre)["proof"]
    assert base["code"]==r.code()and base["seed"]==i
    folder=root(h,i,k,a)
    folder.mkdir(exist_ok=True)
    path=folder/"exam.json"
    assert k in c.KINDS and a in c.ARMS+("before",)
    oldroot=prior.root(h,i,k,"product")
    if a=="before":
        folder2=oldroot
        template=read(oldroot/"replay.json")["proof"]
        assert template==read(oldroot/"exam.json")["proof"]and template["code"]==prior.sources()
        model,_=prior.r.load(h,i,k,"product")
        assert lib.digest(model)==template["net"]
    else:
        folder2=folder
        model,_=r.load(h,i,k,a)
    data=dict(seed=i,reader=k,arm=a,code=sources(),prior=seal(pre.read_bytes()),
        net=lib.digest(model)if model else "none",width=model.width if model else 0,
        params=model.n if model else 0,fit=seal((folder2/"repeat.json").read_bytes())if model else "none",
        parents={},panels={},resume={})
    if again:old=read(path)["proof"]
    else:assert not path.exists()
    holders=("slots",)if k=="rc"else r.HOLD
    order=-1 if again else 1
    minds={}
    for v in holders:
        brain,b,parent_digest=vault.load(h,i,v)
        assert lib.digest(brain)==b["last"] and parent_digest==base["parents"][v]
        data["parents"][v]=dict(net=b["last"],source=parent_digest,n=brain.n,width=brain.width)
        minds[v]=brain
    for n in d.PANELS[::order]:
        r.free(h)
        rows={s:{}for s in holders}
        for j in range(d.GROUPS)[::order]:
            batch=d.held(n,j)
            x=batch[0]
            assert seal(*batch)==base["schedule"][n][j]
            z,trace=model.flow(x)
            events=c.emit(x,z)
            for v in holders[::order]:
                brain=minds[v]
                out,pos,state=c.integrate(brain,events)
                if model:
                    state=torch.cat((trace,state),-1)
                    if j==0 and n=="spaced":
                        file=folder/(v+".npy")
                        data["resume"][v]=restore(file,x,model,brain,(out,pos,state,events,z),again)
                    if n=="hidden":
                        for thing in (out,pos,state):
                            assert torch.equal(thing[:,::2],thing[:,1::2])
                row=proof(batch,out,pos,state,events)
                if a=="before"and n not in d.FRESH:assert row==template["panels"][v+"_"+n][j]
                if again:assert row==old["panels"][v+"_"+n][j]
                rows[v][j]=row
        for v in holders:data["panels"][v+"_"+n]=[rows[v][j]for j in range(d.GROUPS)]
        print("FLYKEEP",i,k,a,n,round(time.monotonic()-start,2),flush=True)
    if model:assert lib.digest(model)==data["net"]
    for v in holders:assert lib.digest(minds[v])==data["parents"][v]["net"]
    if again:assert data==old
    lib.save(folder/"replay.json"if again else path,dict(proof=data,seconds=time.monotonic()-start))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    assert sys.argv[5]in ("exam","replay")
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4],sys.argv[5]=="replay")
