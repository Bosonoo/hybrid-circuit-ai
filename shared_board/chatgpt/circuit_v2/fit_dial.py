"""Fit three sets of current weights for physical workspace focus."""
import argparse
from dataclasses import replace,asdict
from pathlib import Path
import hashlib
import time
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
from torch.nn import functional as F
import assembly
import checkpoint as ck
from compare_hand import Compare
from contract import Config
from dial import contacts,spatial,voltage,switch,Dial,SIZE,TAB,ENTER
import contract as io
import dial_world as world
from fit_mature import parent_check
from join_union import neutral
from trainer import now
from visit_full import fp,write,read


UPDATES=1000
BATCH=128
LR=.05


def fingerprint(*rows):
    h=hashlib.sha256()
    for t in rows:
        h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()


def observe(deck,kernel):
    # Same strip under each allowed focus. The emitted key determines
    # which frame the next tick sees. Recompute all light from the deck.
    icon,rim=[],[]
    for i in range(0,len(deck.start),128):
        part=world.Deck(*(v[i:i+128] for v in deck))
        positions=[]
        for slot in range(4):
            pixels=world.paint(part,torch.full_like(part.start,slot))
            positions.append(contacts(pixels,kernel))
        icon.append(torch.stack([x[0] for x in positions],1))
        rim.append(torch.stack([x[1] for x in positions],1))
    return torch.cat(icon),torch.cat(rim)


def samples(deck,features):
    rows=torch.arange(len(deck.start))
    x=spatial(*(v[rows,deck.start] for v in features))
    return x,world.ideal(deck)


def optimize(folder,seed,x,y):
    w=torch.zeros(3,SIZE,requires_grad=True)
    rng=torch.Generator().manual_seed(seed+world.PRACTICE)
    optimizer=torch.optim.Adam([w],lr=LR)
    def step():
        take=torch.randint(len(y),(BATCH,),generator=rng)
        optimizer.zero_grad(set_to_none=True)
        loss=F.cross_entropy(F.linear(x[take],w),y[take])
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_([w],1.,error_if_nonfinite=True)
        optimizer.step()
        return dict(weights=w.detach().clone(),target=y[take].clone(),
               norm=norm.item(),loss=loss.item(),acts=voltage(x[take],w.detach()).argmax(1))
    def run10():
        return [step() for _ in range(10)]
    curve=[]
    gap=None
    for j in range(1,UPDATES+1):
        z=step()
        curve.append(dict(update=j,norm=z["norm"],loss=z["loss"]))
        if j==100:
            item=write(folder,"step100",dict(step=j,weights=w.detach().clone(),opt=optimizer.state_dict(),
                  generator=rng.get_state(),source=fingerprint(x,y),batch=BATCH,lr=LR))
            before=run10()
            def restore():
                r=read(item,"cpu")
                assert r["source"]==fingerprint(x,y) and r["step"]==j
                with torch.no_grad():
                    w.copy_(r["weights"])
                optimizer.load_state_dict(r["opt"])
                rng.set_state(r["generator"])
            restore()
            after=run10()
            gap=max(ck.differences(a,b) for a,b in zip(before,after,strict=True))
            assert gap==0. and all(torch.equal(a["acts"],b["acts"]) for a,b in zip(before,after,strict=True))
            restore()
    ck.record(folder/"trajectory.json",curve)
    return w.detach(),dict(first=curve[0]["loss"],last=curve[-1]["loss"],peak=max(v["norm"] for v in curve),
                 restart_gap=gap,replayed=10,reference=item,digest=fingerprint(x,y))


def direct(deck,features,weights):
    x,y=samples(deck,features)
    votes=voltage(x,weights)
    actions=(votes[:,1:]>=.65).long() @ torch.tensor([1,2])
    valid=y!=0
    return dict(n=len(y),shown=int(valid.sum()),correct=int(((actions==y)&valid).sum()),
        false=int(((actions!=0)&~valid).sum()),miss=int(((actions==0)&valid).sum()),
        switched=int(((actions!=0)&(actions!=y)&valid).sum()),digest=fingerprint(x,y),
        exact=int((actions==y).sum()),minimum=float(votes.gather(1,y[:,None]).min()))


def loop(deck,features,weight,drop=False):
    n=len(deck.start)
    body=io.rest(torch.zeros(n,2))
    keys=torch.zeros(n,io.K+1)
    zero=body.cursor.new_zeros
    y=io.Output(zero(n,5),zero(n,2),zero(n,5),keys,zero(n,4),zero(n,1))
    state=world.reset(deck)
    row=torch.arange(n)
    steps=torch.full((n,),world.LIMIT)
    presses=torch.zeros(n,dtype=torch.long)
    trace=[]
    for t in range(world.LIMIT):
        currents=spatial(*(x[row,state.focus] for x in features))
        act=voltage(currents,weight)
        new=switch(keys,act,(state.chosen<0)[:,None],state.keys)
        cmd=io.propose(y._replace(keys=new),body._replace(keys=state.keys))
        pulses=cmd.keys>state.keys
        trace.append(pulses[:,[TAB,ENTER]].clone())
        presses+=pulses.sum(1)
        steps=torch.where(pulses[:,ENTER],t,steps)
        state=world.action(state,cmd.keys,torch.full_like(state.focus,bool(drop),dtype=torch.bool))
    yes=deck.aim>=0
    ok=(state.chosen==deck.aim)&yes
    off=(state.chosen>=0)&~ok
    violation=(~yes)&(presses>0)
    events=torch.stack(trace,1)
    return dict(n=n,yes=int(yes.sum()),right=int(ok.sum()),wrong=int(off.sum()),denied=int(violation.sum()),
        held=int(state.keys.any(1).sum()),taps=int(presses.sum()),dropped=int(state.misses.sum()),
        times=[int(((steps==i)&ok).sum()) for i in range(world.LIMIT)],sequence=fingerprint(events),
        edges=[int(z) for z in events.sum((0,1))],by_kind=[int((presses[deck.mode==i]>0).sum()) for i in range(5)])


def panel(origin,deck,features,w):
    icon,rim=features
    results=[]
    for name,coeff,f in (("full",w,features),("zero",torch.zeros_like(w),features),
                ("no_rim",w,(icon,torch.zeros_like(rim))),("exchange",w,(icon.roll(1,2),rim))):
        first=direct(deck,f,coeff)
        for drop in (False,True) if name=="full" else (False,):
            out=loop(deck,f,coeff,drop)
            passed=first["correct"]>=.99*first["shown"] and first["false"]==0 and (
                out["right"]>=.98*out["yes"] and out["wrong"]==out["denied"]==out["held"]==0)
            results.append(dict(origin=origin,arm=name,drop=drop,direct=first,roll=out,thresholds=passed))
    return results


@torch.no_grad()
def build(a):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    parent=parent_check(a.checkpoint,"compare.json")
    old,d=assembly.load(a.checkpoint,"cpu")
    seed=old.core.seed
    assert parent["verified"] and seed==parent["seed"] and type(old) is Compare
    cfg=replace(Config(**d["config"]),stage="rehearse_dial")
    src=ck.source()
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    meta=dict(seed=seed,stage=cfg.stage,checkpoint_parent=a.checkpoint,source=parent["sha256"],
              device="cpu",os_input=False,usd=0.,steps=UPDATES,lr=LR,clip=1.,batch=BATCH,optimizer="Adam",
              practice=world.PRACTICE+seed,tests=[world.NORMAL,world.HARD],scenes=world.COUNT,
              prior="permission supplied during short focus test",schedule="constant")
    ck.record(folder/"settings.json",dict(**meta,at=now(),sources=src,config=asdict(cfg)))
    practice=world.make(meta["practice"],world.COUNT)
    x,y=samples(practice,observe(practice,old.filters))
    del practice
    t=time.perf_counter()
    with torch.enable_grad():
        weight,training=optimize(folder,seed,x,y)
    training["seconds"]=time.perf_counter()-t
    print("fit",training,flush=True)
    net=Dial(seed).eval()
    net.load_state_dict(dict(d["model"],dial=weight),strict=True)
    net.core.refresh()
    before=old.initial(2)
    obs=neutral(before)
    original=old.tick(obs,before)
    gap=ck.differences(net.tick(obs,net.initial(2)),original)
    assert gap==0.
    pt=write(folder,"u001000",dict(d,config=asdict(cfg),stamp=cfg.stamp(),model=net.state_dict(),
                  sources=src,assembly=dict(**meta,training=training)))
    after,stored=assembly.load(pt,"cpu")
    assert all(torch.equal(v,stored["model"][k]) for k,v in d["model"].items())
    assert torch.equal(weight,stored["model"]["dial"]) and type(after) is Dial
    assert ck.differences(after.tick(obs,after.initial(2)),original)==0.
    dims=after.dimensions(after.initial(1))
    assert dims["state"]==parent["dimensions"]["state"]
    assert dims["additions"]==parent["dimensions"]["additions"]+weight.numel()
    results=[]
    for origin in meta["tests"]:
        deck=world.make(origin,world.COUNT,hard=origin==world.HARD)
        panels=panel(origin,deck,observe(deck,after.filters),after.dial)
        ck.record(folder/f"test_{origin}.json",panels)
        results+=panels
        print(origin,[(v["arm"],v["roll"]["right"],v["roll"]["wrong"],v["roll"]["denied"]) for v in panels])
    good=all(r["thresholds"]==(r["arm"]=="full") for r in results)
    ck.record(folder/"dial.json",dict(**meta,checkpoint=pt,sha256=fp(pt),verified=True,thresholds=good,
              training=training,dimensions=dims,neutral=gap,same=len(d["model"]),weights=weight.tolist()))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    build(p.parse_args())
