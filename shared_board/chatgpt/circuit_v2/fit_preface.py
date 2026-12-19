"""Fit six request currents and a short release contact on the same name lessons."""
import argparse
from dataclasses import replace,asdict
import hashlib
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from torch.nn import functional as F
import accord
import accord_exam as ax
import assembly
import checkpoint as ck
from contract import Config
from fit_mature import parent_check
import preface as p
import release
import thread_world as w
from trainer import now
from visit_full import write,fp


class Linear:
    def __init__(self,features,outputs):
        self.gram=torch.zeros(features+1,features+1,dtype=torch.float64)
        self.cross=torch.zeros(features+1,outputs,dtype=torch.float64)

    def add(self,x,y):
        inputs=F.pad(x.double(),(0,1),value=1.)
        self.gram+=inputs.T @ inputs
        self.cross+=inputs.T @ y.double()

    def assign(self,layer):
        reg=self.gram[-1,-1]*p.RIDGE*torch.eye(len(self.gram),dtype=torch.float64)
        reg[-1,-1]=0.
        fit=torch.linalg.solve(self.gram+reg,self.cross).float()
        assert fit.isfinite().all()
        layer.weight.copy_(fit[:-1].T)
        layer.bias.copy_(fit[-1])
        return dict(observations=int(self.gram[-1,-1]),positive=self.cross[-1].tolist())


def learn(net,reference):
    inquiry=Linear(p.z.FEATURES,p.t.ROWS)
    beginning=Linear(p.WINDOW,1)
    initial=torch.zeros(p.t.ROWS,p.t.VOCAB)
    digest=hashlib.sha256()
    for j,(role,size,names,lessons) in enumerate(w.course()):
        x,y,_=w.packet(role,size,lessons)
        for arr in (x,y):
            digest.update(arr.numpy().tobytes())
        n=len(names)
        trace=p.z.charge(torch.zeros(n,p.z.FEATURES),x,net.code,True)
        assert torch.equal(x==0,(x[:1]==0).expand_as(x))
        ends=(x[0]==0).nonzero().flatten()
        assert len(ends)==2*len(lessons)
        targets=torch.zeros(n,len(ends),p.t.ROWS)
        first=torch.zeros(n,x.shape[1],1)
        for turn,(_,kind) in enumerate(lessons):
            boundary=int(ends[turn*2])
            # The training transcript contributes the start time only to the
            # loss. No such offset is available to the transition.
            index=boundary+3
            first[:,index,0]=1.
            if kind==1:
                answer=y[:,index:int(ends[2*turn+1])]
                role_id=answer.amax(1)-p.t.ROWS
                assert role_id.eq(w.ROLES.index(role)).all()
                positions=torch.arange(n)
                targets[positions,turn*2,role_id]=1.
                initial.index_add_(0,role_id,F.one_hot(x[:,index+1],p.t.VOCAB).float())
        inquiry.add(trace[:,ends-1].flatten(0,1),targets.flatten(0,1))
        beginning.add(trace[:,:,:p.WINDOW].flatten(0,1),first.flatten(0,1))
        if j%6==5:
            print(j+1,"of 24 practice groups",flush=True)
    assert reference==digest.hexdigest()
    learned=p.Initiation()
    evidence=inquiry.assign(learned.ask)
    when=beginning.assign(learned.start)
    assert initial.sum(1).eq(128).all()
    learned.next.copy_(initial/initial.sum(1,keepdim=True))
    return learned,dict(request=evidence,start=when,next=initial.tolist())


@torch.no_grad()
def run(a):
    start=time.perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    release.legacy().cl.FAST["on"]=False
    prior=parent_check(a.checkpoint,"accord_all.json")
    net,state=assembly.load(a.checkpoint,"cpu")
    seed=net.core.seed
    assert type(net) is accord.Accord and prior["seed"]==seed
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    src=ck.source()
    config=replace(Config(**state["config"]),stage="rehearse_preface")
    settings=dict(parent=a.checkpoint,source=prior["sha256"],seed=seed,dock=prior["dock"],dock_sha=prior["dock_sha"],
          labels=prior["teacher"],stage=config.stage,window=p.WINDOW,roles=w.ROLES,practice=384,
          penalty=p.RIDGE,range=[.60,.80],device="cpu",os_input=False,usd=0.,updates=0)
    ck.record(folder/"settings.json",dict(**settings,at=now(),sources=src))
    launch,fit=learn(net.core,prior["teacher"])
    changed={"core.launch."+k:v for k,v in launch.state_dict().items()}
    counts=dict(additional=sum(v.numel() for v in changed.values()),live=p.t.ROWS)
    assert not changed.keys()&state["model"].keys()
    new=dict(state["model"],**changed)
    path=write(folder,"preface",dict(state,model=new,config=asdict(config),stamp=config.stamp(),
                assembly=dict(**settings,**counts),sources=src))
    model,restored=assembly.load(path,"cpu")
    assert type(model) is p.Preface and ck.differences(model.state_dict(),new)==0.
    assert all(torch.equal(restored["model"][k],v) for k,v in state["model"].items())
    dims=model.dimensions(model.initial(1))
    assert dims["additions"]==prior["dimensions"]["additions"]+counts["additional"]
    for key,n in dims["state"].items():
        assert n==prior["dimensions"]["state"][key]+(p.t.ROWS if key=="charges" else 0)
    card=dict(**settings,**counts,checkpoint=path,sha256=fp(path),verified=True,dimensions=dims,
              fit=fit,seconds=time.perf_counter()-start)
    ck.record(folder/"preface.json",card)
    ck.record(folder/"fixture.json",ax.fixtures(model,seed,prior["dock"]))
    ck.record(folder/"complete.json",counts)
    print(seed,counts,fit["request"],fit["start"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--checkpoint",required=True)
    run(cli.parse_args())
