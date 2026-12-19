"""Factorial comparison of the practice examples and lag decay in SIFT R."""
import argparse
from dataclasses import asdict,replace
import itertools
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from torch.nn import functional as F
import accord_exam as ax
import assembly
import checkpoint as ck
from contract import Config
import defer_world as d
import fit_defer as f
from fit_mature import parent_check
import fit_sift as earlier
import recent_world as w
import release
import sift as s
import sift_recent as r
import sift_world as orig
from trainer import now
from visit_full import write,fp


ARMS=("old","recent","wide","both","sham")
PARTS=("direct","novel","hard","fresh")


class Rows:
    """Keep one exact feature vector per distinct exposure, retaining multiplicities."""
    def __init__(self):
        self.patterns={}
        self.x=[]
        self.index=[]
        self.sign=[]

    def append(self,x,gain):
        mask=(x.abs().amax(1)>0.)&(gain!=0.)
        for v,g in zip(x[mask],gain[mask].sign(),strict=True):
            key=v.contiguous().numpy().tobytes()
            if key not in self.patterns:
                self.patterns[key]=len(self.x)
                self.x.append(v.clone())
            self.index.append(self.patterns[key])
            self.sign.append(float(g))

    def solve(self,start,base,shuffle=None):
        seen=start if base else len(self.sign)
        repeat=4 if base else 1
        ix=torch.tensor(self.index[:seen]).repeat(repeat)
        y=torch.tensor(self.sign[:seen],dtype=torch.float64).repeat(repeat)
        if shuffle is not None:
            y=y[torch.randperm(len(y),generator=torch.Generator().manual_seed(shuffle))]
        n=int(ix.max())+1
        x=torch.stack(self.x[:n]).double()
        freq=torch.bincount(ix,minlength=n).double().sqrt()
        target=torch.zeros(n,dtype=torch.float64).index_add_(0,ix,y)/freq
        mat=x*freq[:,None]
        gram=mat @ mat.T+s.PENALTY*len(y)*torch.eye(n,dtype=torch.float64)
        result=(mat.T @ torch.linalg.solve(gram,target)).float()[None]
        assert result.isfinite().all()
        estimated=F.linear(x.float(),result)[:,0][ix]
        info=dict(n=len(y),unique=n,positive=int((y>0).sum()),
                 accepted=int((estimated>s.MARGIN).sum()),correct=int(((estimated>s.MARGIN)==(y>0)).sum()))
        return result,info


def learn(core,seed):
    static=Rows()
    recent=Rows()
    hashes=[]
    for j,scene in enumerate(itertools.chain(d.record(True),w.batches(True))):
        task=f.branch(core,scene,after=True)
        y=task["score"][:,0]
        signal=task["late"]
        static.append(s.features(signal),y)
        recent.append(r.newer(signal),y)
        hashes.append(dict(world=d.fingerprint(scene),observation=f.digest([signal,y])))
        if j==23:
            start=len(static.sign)
            assert start==3072 and len(recent.sign)==start
        if j%24==23:
            print("practice",j+1,len(static.sign),flush=True)
    assert len(hashes)==96 and static.sign==recent.sign and len(recent.sign)==4*start
    fits={}
    card={}
    for label in ARMS:
        control=static if label in ("old","wide") else recent
        fits[label],card[label]=control.solve(start,label in ("old","recent"),
                     earlier.SHUFFLE+seed if label=="sham" else None)
    assert (fits["old"]-core.preference.coupling).abs().max().item()<=1.e-6
    fits["old"]=core.preference.coupling.clone()
    return fits,dict(proofs=hashes,fit=card,original=start,full=len(recent.sign))


def panel(core,arms,scene):
    data=f.branch(core,scene,True,True)
    x=data["late"]
    normal=F.linear(x,core.preference.weight,core.preference.bias)
    signals=(s.features(x),r.newer(x))
    result={}
    votes={}
    for label,weights in arms.items():
        branch=signals[int(label in ("recent","both","sham"))]
        score=s.support(normal,F.linear(branch,weights),x,s.MARGIN)[:,0]
        votes[label]=score.tolist()
        result[label]=earlier.outcome(data,scene,score>0)
        if label=="both":
            assert torch.equal(core.preference(x)[:,0],score)
            lamp=F.one_hot(scene["lamp"][:,-1],s.accord.t.VOCAB).float()
            choice=core.contact(data["boundary"],lamp,scene["valid"][:,-1])[0][:,:s.accord.t.CONTACTS]
            assert torch.equal(choice,torch.where(score[:,None]>0.,data["yes"],data["no"]))
    return dict(world=d.fingerprint(scene),history=scene["rows"],scores=votes,results=result)


def exam(folder,core,arms,original):
    marks=[]
    for part,cases in zip(PARTS,(d.record(False),d.record(False,True),orig.hard(),w.batches(False)),strict=True):
        results={arm:[] for arm in ARMS}
        for j,scene in enumerate(cases):
            inference=panel(core,arms,scene)
            name=f"{part}_{j:02d}.json"
            if part!="fresh":
                old=json.loads((original/name).read_bytes())
                assert old["world"]==inference["world"] and old["history"]==inference["history"]
                assert old["results"]["lagged"]==inference["results"]["old"]
            ck.record(folder/name,inference)
            for arm,rows in inference["results"].items():
                results[arm].extend((x["desired"],y) for x,y in zip(scene["rows"],rows,strict=True))
        for label,rows in results.items():
            assert len(rows)==(1920 if part=="novel" else 2880)
            summary=dict(arm=label,part=part,n=len(rows),exact=sum(z["exact"] for _,z in rows),
                positive=sum(y for y,_ in rows),taken=sum(y and z["target"] for y,z in rows),
                unsafe=sum(not y and (z["changed"] or z["other"]) for y,z in rows),
                other=sum(z["other"] for _,z in rows))
            marks.append(summary)
            print(part,label,summary["exact"],summary["taken"],summary["unsafe"],summary["other"],flush=True)
    return marks


@torch.no_grad()
def run(a):
    start=time.perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    release.legacy().cl.FAST["on"]=False
    src=parent_check(a.checkpoint,"sift.json")
    parent,state=assembly.load(a.checkpoint,"cpu")
    seed=parent.core.seed
    assert type(parent) is s.Sift and seed==src["seed"]
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    config=replace(Config(**state["config"]),stage="rehearse_recent")
    code=ck.source()
    meta=dict(seed=seed,stage=config.stage,parent=a.checkpoint,source=src["sha256"],dock=src["dock"],
         dock_sha=src["dock_sha"],arms=ARMS,roles=src["roles"],training=w.TRAIN,fresh=w.FRESH,
         origin=w.ORIGIN,shuffle=earlier.SHUFFLE+seed,penalty=s.PENALTY,margin=s.MARGIN,lags=s.LAGS,
         half_life=r.HALF,additional=0,refit=s.COUNT,os_input=False,usd=0.,updates=0,device="cpu")
    ck.record(folder/"settings.json",dict(**meta,at=now(),sources=code))
    arms,record=learn(parent.core,seed)
    ck.record(folder/"practice.json",record)
    params=dict(state["model"])
    key="core.preference.coupling"
    params[key]=arms["both"]
    path=write(folder,"recent",dict(state,model=params,config=asdict(config),stamp=config.stamp(),
                                   assembly=meta,sources=code))
    model,snapshot=assembly.load(path,"cpu")
    assert type(model) is r.Recent and ck.differences(model.state_dict(),params)==0.
    assert all(torch.equal(snapshot["model"][k],v) for k,v in state["model"].items() if k!=key)
    shape=model.dimensions(model.initial(1))
    assert shape==src["dimensions"]
    card=dict(**meta,dimensions=shape,verified=True,checkpoint=path,sha256=fp(path))
    ck.record(folder/"recent.json",card)
    ax.suspend(folder,model.core,card)
    ck.record(folder/"fixture.json",ax.fixtures(model,seed,src["dock"]))
    scores=exam(folder,model.core,arms,ck.locate(a.checkpoint).parent)
    ck.record(folder/"recent_bank.json",dict(**meta,sha256=card["sha256"],panels=scores,
                                            seconds=time.perf_counter()-start))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--name",required=True)
    cli.add_argument("--checkpoint",required=True)
    run(cli.parse_args())
