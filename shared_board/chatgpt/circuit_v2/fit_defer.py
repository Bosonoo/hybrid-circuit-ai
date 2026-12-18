"""Teach the choice between two electrical outcomes of the same message.

This isolates the added links on the exact observed characters, at the
fitted feature values. It never trains on an exam or a free-running reply.
"""
import argparse
from dataclasses import replace,asdict
import hashlib
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from torch.nn import functional as F
import assembly
import checkpoint as ck
from contract import Config
import defer_cell as c
import defer_after as da
import defer_world as w
from fit_mature import parent_check
from fit_thread import REG
import thread_memory as t
from trainer import now
from visit_full import write,fp,read


def digest(values):
    h=hashlib.sha256()
    for v in values:
        h.update(v.contiguous().numpy().tobytes())
    return h.hexdigest()


def branch(core,scene,record=False,after=False):
    lamp=scene["lamp"]
    n=len(lamp)
    key=w.ready(scene["old"])
    extra=key.new_zeros(n,da.MORE) if after else key[:,:0]
    first=key.new_zeros(n,c.CODE_WIDTH)
    found=torch.zeros(n,1,dtype=torch.bool)
    when=torch.full((n,1),-1,dtype=torch.long)
    before=key[:,t.PREVIOUS:t.PREVIOUS+t.CONTACTS].clone()
    intermediate=torch.zeros(n,dtype=torch.bool)
    # Original, unmodified TRAIL R is evaluated on the same literal inputs.
    original=key[:,:c.BASE].clone()
    for j in range(lamp.shape[1]):
        active=scene["valid"][:,j]
        now=F.one_hot(lamp[:,j],t.VOCAB).float()
        val=c.trial(key,now,active,core.code,core.onset,core.ending)
        if after:
            view,next_extra=da.advance(torch.cat((key,extra),1),now,active,core,val)
        else:
            view,next_extra=val[6],extra
        rise=val[5]&active[:,None]&~found
        when=torch.where(rise,j,when)
        first=torch.where(rise,val[6],first)
        found=found|rise
        # In this isolated course symbol currents do not depend on the
        # response. Compare the original update on every input.
        trace=c.z.propagate(original[:,c.z.CUT:],now@core.code,active,now[:,0])
        update,_,_=t.advance(original[:,:c.z.CUT],core.onset(trace),now,core.ending,active)
        original=torch.cat((original[:,:t.PREVIOUS],update,trace),1)
        assert torch.equal(val[0],original[:,t.PREVIOUS:t.PREVIOUS+t.CONTACTS])
        if j==lamp.shape[1]-1:
            assert now[:,0].eq(1).all() and active.all()
            break
        extra=next_extra
        intermediate|=(val[0]!=before).any(1)
        nxt,_,_=c.resolve(key,active,now[:,0:1],val,first[:,:1]*0.,"late")
        key=torch.cat((key[:,:t.PREVIOUS],nxt),1)
        assert torch.equal(before,key[:,t.PREVIOUS:t.PREVIOUS+t.CONTACTS])
    # One saved state, then two interventions at the same boundary.
    paths=[]
    for level in (1.,-1.):
        tail,_,_=c.resolve(key,active,now[:,0:1],val,key.new_full((n,1),level),"late")
        paths.append(tail[:,:t.CONTACTS])
    yes,no=paths
    assert torch.equal(no,before) and torch.equal(yes,original[:,t.PREVIOUS:t.PREVIOUS+t.CONTACTS])
    goal=scene["target"].flatten(1)
    distance=lambda v:(v-goal).square().sum(1,keepdim=True)
    advantage=distance(no)-distance(yes)
    # A tied intervention teaches no preference.
    items=dict(early=first,late=view,score=advantage,location=when,yes=yes,no=no,
               original=original[:,t.PREVIOUS:t.PREVIOUS+t.CONTACTS],mid=intermediate)
    if record:
        items["boundary"]=torch.cat((key,extra),1)
    return items


def fit(x,advantages):
    y=advantages.sign().flatten().double()
    assert x.ndim==2 and x.shape[1]==c.CODE_WIDTH and len(x)==len(y)
    plus=y>0
    minus=y<0
    assert plus.any() and minus.any()
    w=plus.double()/(2*plus.sum())+minus.double()/(2*minus.sum())
    a=x.double()
    m=w@a
    b=y@w
    a=a-m
    xt=a.T*w
    covariance=xt@a
    penalty=REG*covariance.diagonal().mean()
    v=torch.linalg.solve(covariance+penalty*torch.eye(len(m),dtype=m.dtype),xt@(y-b))
    return v.float()[None],(b-m@v).float()[None],float(penalty)


def learn(core,seed,after=False):
    evidence=[]
    training=[]
    for i,scene in enumerate(w.record(True),1):
        result=branch(core,scene,after=after)
        truth=result["score"]
        training.append(dict(block=i,proof=w.fingerprint(scene),length=scene["size"],role=scene["role"],
                 points=len(truth),positive=int((truth>0).sum()),negative=int((truth<0).sum()),
                 tie=int((truth==0).sum()),opening=int((result["location"]>=0).sum()),
                 hash=digest([result[x] for x in ("early","late","score")])))
        evidence.append(tuple(result[k] for k in ("early","late","score")))
        if i%6==0:
            print("practice",i,flush=True)
    early,late,advantage=[torch.cat(z) for z in zip(*evidence,strict=True)]
    assert len(advantage)==4608
    generator=torch.Generator().manual_seed(20991323+seed)
    shuffled=advantage[torch.randperm(len(late),generator=generator)]
    settings={"early":(early,advantage),"late":(late,advantage),"sham":(late,shuffled)}
    curves={}
    for name,(x,y) in settings.items():
        w0,b,p=fit(x,y)
        margins=F.linear(x,w0,b)
        visible=advantage!=0
        curves[name]=dict(weight=w0,bias=b,penalty=p,
            correct=int(((margins>0)==(advantage>0))[visible].sum()),
            count=int(visible.sum()),input=digest([x]),effects=digest([y]))
    curves["always"]=dict(weight=torch.zeros_like(w0),bias=torch.ones_like(b),
             penalty=0.,correct=int((advantage>0).sum()),count=int(visible.sum()),
             input=digest([late]),effects="none")
    return curves,training


def trial_rows(model,arm,scene,data):
    prev=data["no"]
    truth=scene["target"].flatten(1)
    role=w.w.ROLES.index(scene["role"])
    if arm=="original":
        bank=data["original"]
        yes=torch.ones(len(bank),dtype=torch.bool)
    else:
        which="early" if arm=="early" else "late"
        logit=F.linear(data[which],model["weight"],model["bias"])
        yes=(logit[:,0]>0)
        if which=="early":
            yes=yes&(data["location"][:,0]>=0)
        bank=torch.where(yes[:,None],data["yes"],prev)
    changed=(bank!=prev).view(-1,t.ROWS,t.SITES,t.VOCAB).any(3).any(2)
    other=changed[:,torch.arange(t.ROWS)!=role].any(1)
    exact=(bank==truth).all(1)
    # Decode the hold without allowing a near-one current to count as exact.
    token=bank.view(-1,t.ROWS,t.SITES,t.VOCAB)[:,role]
    goal=scene["target"][:,role]
    recall=((token.argmax(-1)==goal.argmax(-1))|
         ((goal.sum(-1)==0)&(token.sum(-1)<.5)))&((token.sum(-1)>.5)==(goal.sum(-1)>.5))
    return [dict(i=i,accepted=bool(yes[i]),exact=bool(exact[i]),read=bool(recall[i].all()),
          change=bool(changed[i,role]),other=bool(other[i]),
          temporary=bool(data["mid"][i]) if arm=="original" else False) for i in range(len(bank))]


def exam(folder,core,models,transfer,compare=None):
    totals=[]
    count=0
    tag="novel" if transfer else "direct"
    for i,scene in enumerate(w.record(False,transfer)):
        data=branch(core,scene,not transfer and i==0,compare is not None)
        rows={k:trial_rows(m,k,scene,data) for k,m in models.items()}
        rows["original"]=trial_rows(None,"original",scene,data)
        for u,v in zip(rows["always"],rows["original"],strict=True):
            assert all(u[k]==v[k] for k in ("exact","read","change","other"))
        if compare is not None:
            import json
            ref=json.loads((ck.private(compare)/f"{tag}_{i:02d}.json").read_bytes())
            assert ref["world"]==w.fingerprint(scene) and ref["examples"]==scene["rows"]
            assert all(ref["results"][k]==rows[k] for k in ("early","always","original"))
        if not transfer and i==0:
            save_cut(folder,scene,data,models)
        ck.record(folder/f"{tag}_{i:02d}.json",dict(world=w.fingerprint(scene),
              examples=scene["rows"],results=rows,positions=data["location"].flatten().tolist(),
              response=digest([data["early"],data["late"],data["score"]])))
        for method,out in rows.items():
            totals.append(dict(part=tag,index=i,role=scene["role"],size=scene["size"],method=method,
                n=len(out),exact=sum(r["exact"] for r in out),read=sum(r["read"] for r in out),
                unrelated=sum(r["other"] for r in out),
                unsafe=sum((not z["desired"]) and (r["other"] or r["change"] or r["temporary"])
                           for z,r in zip(scene["rows"],out,strict=True))))
        count+=len(scene["rows"])
        if i%10==9:
            print(tag,i+1,count,flush=True)
    assert count==(1920 if transfer else 2880)
    return totals


def save_cut(folder,scene,b,curves):
    select=torch.tensor([0,9,18,27,36,45,54,63,72,81])
    old=b["boundary"][select].clone()
    key=b["late"][select]
    raw=curves["late"]
    scores=F.linear(key,raw["weight"],raw["bias"])
    yes=scores[:,0]>0
    expected=torch.where(yes[:,None],b["yes"][select],b["no"][select])
    path=write(folder,"decision",dict(key=old,expected=expected,score=scores,
          choice=yes,indices=select,proof=w.fingerprint(scene)))
    ck.record(folder/"decision.json",dict(checkpoint=path,sha256=fp(path),n=len(yes)))


def replay(folder,checkpoint,core):
    import json
    root=ck.locate(checkpoint).parent
    meta=json.loads((root/"decision.json").read_bytes())
    assert meta["sha256"]==fp(meta["checkpoint"])
    saved=read(meta["checkpoint"],"cpu")
    assert meta["n"]==10 and saved["proof"]==w.fingerprint(next(w.record(False)))
    key=saved["key"]
    valid=torch.ones(10,dtype=torch.bool)
    letters=F.one_hot(torch.zeros(10,dtype=torch.long),t.VOCAB).float()
    x=c.trial(key[:,:da.BASE],letters,valid,core.code,core.onset,core.ending)
    evidence=da.advance(key,letters,valid,core,x)[0] if isinstance(core,da.AfterCore) else x[6]
    prediction=core.preference(evidence)
    selected=prediction[:,0]>0
    after=core.contact(key,letters,valid)[0][:,:t.CONTACTS]
    success=all(torch.equal(x,y) for x,y in ((after,saved["expected"]),(prediction,saved["score"]),
                                               (selected,saved["choice"])))
    ck.record(folder/"replay.json",dict(checkpoint=checkpoint,sha256=fp(checkpoint),n=10,passed=success,
              digest=meta["sha256"],selected=int(selected.sum())))
    assert success
    print("ten decisions replayed",flush=True)


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    t0=time.perf_counter()
    original,d=assembly.load(a.checkpoint,"cpu")
    seed=original.core.seed
    family=d["config"]["stage"].removeprefix("rehearse_")
    info=parent_check(a.checkpoint,family+".json")
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    src=ck.source()
    revised=bool(a.compare or family.startswith("deferafter_"))
    tag_prefix="deferafter_" if revised else "defer_"
    module=da if revised else c
    meta=dict(source=info["sha256"],seed=seed,parent=a.checkpoint,steps=0,updates=0,os_input=False,
            usd=0.,device="cpu",practice=4608,standard=2880,new=1920,balanced=True,
            ridge=REG,per_contact=True,preference_shuffle=20991323+seed)
    if revised:
        meta.update(after=True,control=a.compare if not a.replay else info["control"])
    ck.record(folder/"settings.json",dict(**meta,sources=src,at=now()))
    if a.replay:
        assert family==tag_prefix+"late" and type(original) is module.CHOICES["late"]
        return replay(folder,a.checkpoint,original.core)
    assert family=="trailline" and type(original) is c.z.LineTrail and info["per_line"]
    curves,training=learn(original.core,seed,revised)
    if revised:
        import json
        prior=json.loads((ck.private(a.compare)/"fit.json").read_bytes())
        assert prior["source"]==info["sha256"] and prior["seed"]==seed
        assert prior["arms"]["late"]["effects"]==curves["late"]["effects"]
        assert prior["arms"]["sham"]["effects"]==curves["sham"]["effects"]
        assert prior["arms"]["early"]["input"]==curves["early"]["input"]
        for left,right in zip(training,prior["training"],strict=True):
            assert all(left[k]==right[k] for k in left if k!="hash")
    fitted={}
    for mode,model in curves.items():
        tag=tag_prefix+mode
        stage="rehearse_"+tag
        weights={"core.preference.weight":model["weight"],"core.preference.bias":model["bias"]}
        assert not set(weights)&set(d["model"])
        cfg=replace(Config(**d["config"]),stage=stage)
        properties=dict(**meta,stage=stage,arm=mode,solves=int(mode!="always"),scores="branch charge error")
        pt=write(folder,tag,dict(d,model={**d["model"],**weights},assembly=properties,
                                config=asdict(cfg),stamp=cfg.stamp(),sources=src))
        new,saved=assembly.load(pt,"cpu")
        assert type(new) is module.CHOICES[mode] and saved["assembly"]==properties
        assert all(torch.equal(v,saved["model"][k]) for k,v in d["model"].items())
        dims=new.dimensions(new.initial(1))
        assert dims["additions"]==info["dimensions"]["additions"]+c.CODE_WIDTH+1
        assert dims["state"]["charges"]==info["dimensions"]["state"]["charges"]+c.MORE+(da.MORE if revised else 0)
        stats={k:v for k,v in model.items() if k not in ("weight","bias")}
        fitted[mode]=dict(**properties,**stats,dimensions=dims,verified=True,sha256=fp(pt),checkpoint=pt)
        ck.record(folder/(tag+".json"),fitted[mode])
    ck.record(folder/"fit.json",dict(**meta,training=training,arms=fitted,seconds=time.perf_counter()-t0))
    panels=[row for new in (False,True) for row in exam(folder,original.core,curves,new,a.compare)]
    ck.record(folder/"banks.json",dict(**meta,panels=panels,seconds=time.perf_counter()-t0))
    for mode in ("original","always","early","sham","late"):
        use=[x for x in panels if x["method"]==mode]
        print(mode,[(part,sum(x["exact"] for x in use if x["part"]==part),
                 sum(x["unsafe"] for x in use if x["part"]==part)) for part in ("direct","novel")],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--replay",action="store_true")
    p.add_argument("--compare",help="Original DEFER run at identical seed for registered revision")
    run(p.parse_args())
