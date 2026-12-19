"""Project the prior keyboard lesson back to physically safe practice columns.

No new examples, search on the held panels, character-specific exception
or run-time mask. This trainer may conservatively choose no change.
"""
import argparse
from dataclasses import asdict,replace
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import accord_exam as ae
import assembly
import checkpoint as ck
import contract as io
import fit_case as fc
from fit_mature import parent_check
import folio_origin as origin
from page_fit import symbols
from reconnect import Relink,count
import release
from salute import Salute
from trainer import now
from visit_full import fp,write


DIVISIONS=16


def edges(logits,held,key,mods):
    key_logits,mod_logits=logits.split((io.K+1,4),1)
    chance=key_logits.softmax(1)[:,1:]
    selected=chance.argmax(1)
    gate=io.edge(held[:,:io.K],chance)
    actual=(selected+1)*gate.gather(1,selected[:,None])[:,0].long()
    probability=mod_logits.sigmoid()
    out=io.edge(held[:,io.K:],probability)
    weak=(held[:,io.K]>.5)&(mods[:,0]<.5)&(probability[:,0]>.30)
    return actual!=key,out!=mods,weak


def rank(prefix,initial):
    keys,mods,weak=prefix
    miss,bad,_=initial
    new_key=(keys&~miss).sum()
    new_mod=(mods&~bad).sum()
    count=int(keys.sum())
    shift=int(mods[:,0].sum())
    total=count+int(mods.sum())
    extra=int(new_key+new_mod)
    acceptable=not extra and total<=int(miss.sum()+bad.sum())
    return dict(key=count,shift=shift,weak=int(weak.sum()),total=total,
                broken=extra,ok=bool(acceptable))


def choose(rows):
    assert rows[0]["ok"]
    if rows[0]["shift"]==0:
        return 0
    return min((i for i,z in enumerate(rows) if z["ok"]),
               key=lambda i:(rows[i]["shift"],rows[i]["weak"],rows[i]["key"],i))


def fit(net,pad,training,samples):
    v,focus,body,held=samples
    physical=training.articulate.weight
    old=net.articulate.weight
    assert physical.shape==old.shape==(128,65)
    assert torch.equal(physical[:,0],old[:,0])
    answer=old.clone()
    profile=[]
    for column,c in enumerate(symbols()[1:],1):
        ids=torch.full((len(held),),ord(c)-32,dtype=torch.long)
        key,mods=fc.targets(pad,held,ids)
        points=[]
        for i in range(DIVISIONS+1):
            candidate=torch.lerp(old[:,column],physical[:,column],i/DIVISIONS)
            x=torch.cat((focus,candidate.expand(len(held),-1),body),1)
            judged=edges(net.key_logits(v,x),held,key,mods)
            if i==0:
                initial=judged
            points.append(rank(judged,initial))
        fraction=choose(points)
        answer[:,column]=torch.lerp(old[:,column],physical[:,column],fraction/DIVISIONS)
        profile.append(dict(column=column,fraction=fraction,sweep=points))
    assert len(profile)==64
    return answer,profile


@torch.no_grad()
def run(args):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    release.legacy().cl.FAST["on"]=False
    stage="greet" if args.transfer else "caser"
    source=parent_check(args.checkpoint,"salute.json" if args.transfer else "case.json")
    case=origin.addressed(source,parent_check) if args.transfer else source
    relink=origin.calibrated(case,parent_check)
    origin.restored(relink,parent_check)
    net,state=assembly.load(args.checkpoint,"cpu")
    seed=net.core.seed
    assert source["seed"]==case["seed"]==seed
    assert type(net) is (Salute if args.transfer else Relink)
    cfg=replace(io.Config(**state["config"]),stage="rehearse_"+stage)
    meta=dict(seed=seed,stage=cfg.stage,source=source["sha256"],checkpoint_parent=args.checkpoint,
              thresholds=source["thresholds"],case=case["sha256"],baseline=relink["sha256"],
              os_input=False,usd=0.,device="cpu",updates=0,added=0,eligible=8192,
              levels=DIVISIONS+1,weak=.30,observations=case["exemplars"])
    folder=ck.private(args.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(**meta,at=now(),sources=ck.source()))
    start=time.perf_counter()
    if args.transfer:
        adjustment=parent_check(args.transfer,"caser.json")
        assert origin.trimmed(adjustment,parent_check)==case
        meta.update(transfer=args.transfer,paired=adjustment["sha256"])
        donor,_=assembly.load(args.transfer,"cpu")
        answer=donor.articulate.weight.clone()
        assert type(donor) is Relink
        for k,v in donor.state_dict().items():
            if k!="articulate.weight":
                assert torch.equal(v,state["model"][k])
        del donor
        choices=adjustment["fractions"]
    else:
        parent,_=assembly.load(relink["checkpoint"],"cpu")
        data=ck.read(Path(case["checkpoint"]).parent/"u000256.pt")
        assert data["step"]==256 and ck.differences(data["model"],state["model"])==0.
        assert data["assembly"]["source"]==relink["sha256"]
        samples=data["examples"]
        assert all(len(x)==case["exemplars"] for x in samples)
        answer,profile=fit(parent,fc.pp.Pad("cpu"),net,samples)
        ck.record(folder/"sweep.json",profile)
        choices=[v["fraction"] for v in profile]
        del data,parent
    parameters=dict(state["model"])
    parameters["articulate.weight"]=answer.detach()
    label=write(folder,"deploy",dict(state,config=asdict(cfg),stamp=cfg.stamp(),model=parameters))
    test,_=assembly.load(label,"cpu")
    assert ck.differences(parameters,test.state_dict())==0. and count(test.core)==1
    assert type(test) is type(net)
    if torch.equal(net.articulate.weight,answer):
        assert ck.differences(net.state_dict(),test.state_dict())==0.
        check=dict(changed=0,neutral=[0.,0.,0.],route=count(test.core),scope=[])
    else:
        check=fc.compare(net,test)
    dimensions=test.dimensions(test.initial(1))
    assert dimensions==source["dimensions"]
    seconds=time.perf_counter()-start
    fixture=ae.fixtures(test,seed,args.checkpoint)
    ck.record(folder/"fixture.json",fixture)
    result=dict(**meta,sha256=fp(label),checkpoint=label,verified=True,check=check,fractions=choices,
                dimensions=dimensions,selected=sum(k>0 for k in choices),seconds=seconds,
                total_seconds=time.perf_counter()-start,legacy=sum(r["said"]==r["wanted"] for r in fixture),
                lost=sum(r["loss"] for r in fixture))
    ck.record(folder/(stage+".json"),result)
    print(stage,seed,result["selected"],choices,check["changed"],seconds,result["legacy"],flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--transfer")
    cli.add_argument("--name",required=True)
    run(cli.parse_args())
