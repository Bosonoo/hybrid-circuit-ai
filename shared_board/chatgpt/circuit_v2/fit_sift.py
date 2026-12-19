"""Learn lagged evidence on the trial consequences used by DEFER."""
import argparse
from dataclasses import replace,asdict
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import torch.nn.functional as F
import accord
import accord_exam as ax
import assembly
import checkpoint as ck
from contract import Config
import defer_world as d
import fit_defer as f
from fit_mature import parent_check
import release
import sift as s
import sift_world as w
from trainer import now
from visit_full import write,fp


SHUFFLE=21450127
ARMS=("parent","lagged","zero","sham")


def solve(examples,gain):
    """Weighted duplicate reduction is exact for a squared loss."""
    mask=(gain!=0)&(examples.abs().amax(1)>0.)
    x,back,n=torch.unique(examples[mask],dim=0,return_inverse=True,return_counts=True)
    assert 2<=len(x)<256
    weight=n.double().sqrt()
    target=torch.zeros(len(n),dtype=torch.float64).index_add_(0,back,gain[mask].double().sign())/weight
    design=x.double()*weight[:,None]
    inverse=torch.linalg.solve(design @ design.T+s.PENALTY*mask.sum()*torch.eye(len(n),dtype=torch.float64),target)
    result=(design.T @ inverse).float().view(1,-1)
    assert result.isfinite().all()
    value=F.linear(examples,result)[:,0]
    return result,dict(active=int(mask.sum()),unique=len(x),right=int(((gain[mask]>0)==(value[mask]>s.MARGIN)).sum()),
                  low=float(value[mask].min()),high=float(value[mask].max()))


def train(core,seed):
    chosen=[]
    source=[]
    for scene in d.record(True):
        task=f.branch(core,scene,False,True)
        signal=s.features(task["late"])
        chosen.append((signal,task["score"][:,0]))
        source.append(dict(scene=d.fingerprint(scene),proof=f.digest(list(chosen[-1]))))
    x,y=[torch.cat(z) for z in zip(*chosen,strict=True)]
    assert len(y)==4608
    generator=torch.Generator().manual_seed(SHUFFLE+seed)
    shuffled=y.clone()
    mask=(y!=0)&(x.abs().amax(1)>0.)
    shuffled[mask]=y[mask][torch.randperm(int(mask.sum()),generator=generator)]
    w0,fit=solve(x,y)
    random,control=solve(x,shuffled)
    return w0,random,dict(digest=f.digest([x,y]),panels=source,fit=fit,control=control,n=len(y))


def outcome(data,scene,choice):
    # Labels are only used after the score, never in a simulated transition.
    previous=data["no"]
    chosen=torch.where(choice[:,None],data["yes"],previous)
    role=d.w.ROLES.index(scene["role"])
    view=chosen.reshape_as(scene["target"])
    changed=(view!=previous.reshape_as(view)).flatten(2).any(2)
    other=changed[:,torch.arange(accord.t.ROWS)!=role].any(1)
    correct=(view==scene["target"]).flatten(1).all(1)
    target=(view[:,role]==scene["target"][:,role]).flatten(1).all(1)
    return [dict(chosen=bool(choice[k]),exact=bool(correct[k]),target=bool(target[k]),
                 changed=bool(changed[k,role]),other=bool(other[k])) for k in range(len(view))]


def test(net,sham,scene):
    data=f.branch(net,scene,True,True)
    value=data["late"]
    parent=F.linear(value,net.preference.weight,net.preference.bias)
    select=net.preference(value)
    features=s.features(value)
    plain=s.support(parent,F.linear(features,net.preference.coupling),value,0.)
    shuffle=s.support(parent,F.linear(features,sham),value,s.MARGIN)
    levels=dict(parent=parent,lagged=select,zero=plain,sham=shuffle)
    votes={k:v[:,0]>0 for k,v in levels.items()}
    now=F.one_hot(scene["lamp"][:,-1],accord.t.VOCAB).float()
    real=net.contact(data["boundary"],now,scene["valid"][:,-1])[0][:,:accord.t.CONTACTS]
    assert torch.equal(real,torch.where(votes["lagged"][:,None],data["yes"],data["no"]))
    return dict(world=d.fingerprint(scene),history=scene["rows"],
                scores={k:x[:,0].tolist() for k,x in levels.items()},
                results={k:outcome(data,scene,z) for k,z in votes.items()})


def exam(folder,net,sham):
    tables=[]
    for key,group in (("direct",d.record(False)),("novel",d.record(False,True)),("hard",w.hard())):
        results={z:[] for z in ARMS}
        for j,scene in enumerate(group):
            record=test(net,sham,scene)
            ck.record(folder/f"{key}_{j:02d}.json",record)
            for arm,rows in record["results"].items():
                results[arm].extend((z["desired"],r) for z,r in zip(scene["rows"],rows,strict=True))
        for arm,rows in results.items():
            assert len(rows)==(1920 if key=="novel" else 2880)
            x=dict(part=key,arm=arm,n=len(rows),exact=sum(r["exact"] for _,r in rows),
                   positive=sum(y for y,_ in rows),taken=sum(y and r["target"] for y,r in rows),
                   unsafe=sum(not y and (r["other"] or r["changed"]) for y,r in rows),
                   other=sum(r["other"] for _,r in rows))
            tables.append(x)
            print(key,arm,x["exact"],x["taken"],x["unsafe"],x["other"],flush=True)
    return tables


@torch.no_grad()
def run(a):
    t=time.perf_counter()
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    release.legacy().cl.FAST["on"]=False
    info=parent_check(a.checkpoint,"accord_all.json")
    parent,state=assembly.load(a.checkpoint,"cpu")
    seed=parent.core.seed
    assert type(parent) is accord.Accord and info["seed"]==seed and info["method"]=="all"
    root=ck.private(a.name)
    root.mkdir(exist_ok=False)
    src=ck.source()
    config=replace(Config(**state["config"]),stage="rehearse_sift")
    meta=dict(seed=seed,stage=config.stage,parent=a.checkpoint,source=info["sha256"],dock=info["dock"],
             dock_sha=info["dock_sha"],arms=ARMS,penalty=s.PENALTY,margin=s.MARGIN,lags=s.LAGS,
             roles=info["roles"],hard=w.SEED,shuffle=SHUFFLE+seed,additional=s.COUNT,
             usd=0.,device="cpu",os_input=False,updates=0)
    ck.record(root/"settings.json",dict(**meta,at=now(),sources=src,extra=w.EXTRA))
    weights,shuffled,record=train(parent.core,seed)
    ck.record(root/"practice.json",record)
    print(record["fit"],flush=True)
    params=dict(state["model"])
    assert "core.preference.coupling" not in params
    params["core.preference.coupling"]=weights
    path=write(root,"sift",dict(state,model=params,config=asdict(config),stamp=config.stamp(),assembly=meta,sources=src))
    net,saved=assembly.load(path,"cpu")
    assert type(net) is s.Sift and ck.differences(net.state_dict(),params)==0.
    assert all(torch.equal(saved["model"][k],v) for k,v in state["model"].items())
    dims=net.dimensions(net.initial(1))
    assert dims["state"]==info["dimensions"]["state"]
    assert dims["additions"]==info["dimensions"]["additions"]+s.COUNT
    card=dict(**meta,verified=True,checkpoint=path,sha256=fp(path),dimensions=dims)
    ck.record(root/"sift.json",card)
    ax.suspend(root,net.core,card)
    fixture=ax.fixtures(net,seed,info["dock"])
    ck.record(root/"fixture.json",fixture)
    panels=exam(root,net.core,shuffled)
    ck.record(root/"sift_bank.json",dict(**meta,sha256=card["sha256"],panels=panels,seconds=time.perf_counter()-t))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    run(p.parse_args())
