"""A single motion-onset intervention. No real input or screen access."""
import argparse
from dataclasses import asdict,replace
import hashlib
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import torch
import assembly
import contract as io
import checkpoint as ck
from fit_mature import parent_check
from join_union import neutral
import keyworld
import ktask
from rest_exposure import Card,Delayed,Exposure
from rest_hand import Rest
from seam import Dock
from trainer import now
from visit_full import fp,write
import world


OLD=5620019
NEW=20231081
SCENES=(20251083,20271089)


def cards(net,device,cases,origin,fixed):
    rows=[]
    later=[]
    deck=Exposure(device)
    ruler=np.random.default_rng(NEW+79)
    ages=(ruler.choice([10,40,100,180],len(cases)) if origin==NEW else np.full(len(cases),80))
    batch=min(100,len(cases))
    assert len(cases)%batch==0
    deck.age=torch.zeros(batch,device=device)
    loop=None
    for i in range(0,len(cases),batch):
        if origin==OLD:
            deck.age.fill_(.08)
        else:
            deck.age.copy_(torch.as_tensor(ages[i:i+batch],device=device)*.001)
        task=keyworld.make(cases[i:i+batch],origin,"stale",device,i)
        if loop is None:
            loop=Card(net,deck,task,not fixed)
        initial=keyworld.start(net,task)
        log,_=loop.run(task,initial,steps=16)
        tape=log.cpu()
        distances=tape[:,:,-1].sum(1).tolist()
        rows.extend(dict(index=i+j,age=int(ages[i+j]),proposed=int(q[:,4].sum()),
            buttons=int(q[:,3].sum()),keys=int(q[:,9].sum()),applied_keys=int(q[:,1].sum()),
            distance=d,travel=bool(d>.001)) for j,(q,d) in enumerate(zip(tape,distances,strict=True)))
        if origin==NEW:
            # Do not reset the agent, the cursor or the page. Only the
            # environment resumes delivering new frames at time 16.
            new=task._replace(negative=task.negative*0)
            active=io.detach(loop.state,True)
            echo,_=loop.run(new,active,steps=128)
            later.extend(ktask.score(new,loop.state,echo[:,:,:len(ktask.COUNTS)],i))
    total=lambda k:sum(r[k] for r in rows)
    return dict(origin=origin,n=len(rows),fixed=fixed,proof=hashlib.sha256(b"\xff".join(cases)).hexdigest(),
        proposals=total("proposed"),attempts=sum(r["proposed"]>0 for r in rows),moved=total("travel"),
        path=total("distance"),buttons=total("buttons"),keys=total("keys"),applied_keys=total("applied_keys"),
        fresh=ktask.digest(later) if later else None,ready=not any(total(k) for k in
                ("proposed","travel","buttons","keys","applied_keys")),rows=rows,
        failures=[dict(index=r["index"],length=r["length"],kind=r["failure"]) for r in later if not r["complete"]])


def delayed(net,device,origin):
    # Render both themes with distinct layouts and exactly balanced exposure.
    # Use smaller groups to bound graphics memory.
    results=[]
    for k in range(2):
        scene=world.make(origin+13*k,[world.LATE]*100,device,split="dev",theme=k)
        begin=scene.start.clone()
        tape=Delayed(net,scene).run()
        assert torch.equal(begin,scene.start)
        dist=(tape[:,:,6:8]-scene.target[:,:1]).norm(dim=2)
        active=torch.arange(tape.size(1),device=device)[None,:]-scene.appear[:,None]
        successes=(dist<=1.5)&(active>=0)&(active<100)
        for j,(row,x,hit) in enumerate(zip(tape.cpu().numpy(),dist.cpu().numpy(),successes.cpu().numpy(),strict=True)):
            starts=(row[:,2]==0)&(row[:,4]==0)&(row[:,0]>0)
            coast=(row[:,2]==0)&(row[:,4]>0)&(row[:,0]>0)
            peak=float(x[-10:].mean())
            results.append(dict(index=100*k+j,theme=k,low=bool(scene.low[j]),hit=bool(hit.any()),
                 median=float(np.median(x[-10:])),mean=peak,unwanted=int(row[:,1].sum()),
                 unseen_starts=int(starts.sum()),coast=int(coast.sum()),
                 stale_active=int(((row[:,2]==0)&(row[:,4]>0)).sum()),
                 ticks=int(row[:,0].sum()),first=int(np.argmax(hit)) if hit.any() else None))
    def count(k):
        return sum(r[k] for r in results)
    faint=[r["hit"] for r in results if r["low"]]
    normal=[r["hit"] for r in results if not r["low"]]
    return dict(origin=origin,n=len(results),hits=count("hit"),normal=len(normal),ordinary=sum(normal),
              faint=len(faint),low_hits=sum(faint),median=float(np.median([r["median"] for r in results])),
              unwanted=count("unwanted"),unseen_starts=count("unseen_starts"),coast=count("coast"),
              stale_active=count("stale_active"),rows=results)


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    original,d=assembly.load(a.checkpoint,a.device)
    info=parent_check(a.checkpoint,"dock.json")
    seed=original.core.seed
    assert type(original) is Dock and info["verified"] and seed==info["seed"]
    old=ktask.subjects(OLD)
    used={v for k in ktask.ORIGINS for v in ktask.subjects(k)}
    new=keyworld.case_strings(NEW,1000,practice=True,exclude=used)
    assert len(set(new))==1000 and not set(new)&used
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    cfg=replace(io.Config(**d["config"]),stage="rehearse_rest")
    meta=dict(seed=seed,checkpoint_parent=a.checkpoint,stage=cfg.stage,source=info["sha256"],device=a.device,
        steps=0,usd=0.,os_input=False,old=OLD,new=NEW,scenes=SCENES,fresh_length=[5,32])
    source=ck.source()
    ck.record(folder/"settings.json",dict(**meta,at=now(),sources=source,config=asdict(cfg)))
    pt=write(folder,"u001000",dict(d,config=asdict(cfg),stamp=cfg.stamp(),sources=source,assembly=meta))
    revised,data=assembly.load(pt,a.device)
    assert type(revised) is Rest and all(torch.equal(v,data["model"][k]) for k,v in d["model"].items())
    st=original.initial(2)
    obs=io.Observation(*(t.to(a.device) for t in neutral(st)))
    assert ck.differences(revised.tick(obs,st),original.tick(obs,st))==0.
    dims=revised.dimensions(revised.initial(1))
    assert dims["state"]==original.dimensions(original.initial(1))["state"]
    began=time.perf_counter()
    reference={}
    target=[]
    for label,net in (("parent",original),("rest",revised)):
        for test,fixed,deck,origin in (("fixed",True,old,OLD),("free",False,old,OLD),("novel",False,new,NEW)):
            start=time.perf_counter()
            trial=cards(net,a.device,deck,origin,fixed)
            trial["seconds"]=time.perf_counter()-start
            ck.record(folder/f"{label}_{test}.json",trial)
            fresh=trial["fresh"]
            print(seed,label,test,trial["attempts"],trial["moved"],trial["proposals"],trial["keys"],
                  fresh["complete"] if fresh else "",flush=True)
            if label=="rest":
                target.append(trial["ready"] and (fresh is None or fresh["complete"]>=980))
        for origin in SCENES:
            start=time.perf_counter()
            trial=delayed(net,a.device,origin)
            trial["seconds"]=time.perf_counter()-start
            ck.record(folder/f"{label}_{origin}.json",trial)
            print(seed,label,origin,trial["hits"],trial["unseen_starts"],trial["coast"],flush=True)
            if label=="parent":
                reference[origin]=trial["hits"]
            else:
                target.append(trial["hits"]>=reference[origin]-2 and not trial["unwanted"]
                        and not trial["unseen_starts"] and trial["median"]<=1.
                        and trial["ordinary"]>=.95*trial["normal"] and trial["low_hits"]>=.85*trial["faint"])
    ck.record(folder/"rest.json",dict(**meta,checkpoint=pt,sha256=fp(pt),dimensions=dims,
        verified=True,thresholds=all(target),elapsed=time.perf_counter()-began))
    print(seed,pt,target,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--device",choices=("cuda","cpu"),default="cpu")
    p.add_argument("--name",required=True)
    run(p.parse_args())
