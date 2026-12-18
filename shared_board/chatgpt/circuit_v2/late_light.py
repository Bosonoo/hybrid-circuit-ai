"""Control age, frame freshness and presence of a printed lesson separately."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import alias_school as story
from alias_memory import archive
from alias_visits import OwnerPad,Swatch
import assembly
import checkpoint as ck
from chipview import Hush
import contract as io
import paper_window as w
from trainer import now
from visit_full import fp
import word_world

FIRST=15031363
TRAIN=15051367
OTHER=15071371
CONDITIONS=("expired","zero_age","visible","plain")
FIELDS=("enable","speed","move","key","button","old","age","write","underlying")


def brief(tape):
    gate,speed,go,keys,buttons,old,age,write,original=tape.unbind(2)
    n=len(tape)
    stated=(go>.5)
    prior=(original>=.5)&(speed>=.08)
    first=stated.float().argmax(1)[stated.any(1)]
    return dict(n=n,frames=go.numel(),requested=int(stated.any(1).sum()),
            raw=int(stated.sum()),unadjusted=int(prior.sum()),keys=int(keys.any(1).sum()),
            pressure=int(buttons.any(1).sum()),writes=int(write.any(1).sum()),
            max_enable=float(gate.max()),max_speed=float(speed.max()),
            first=int(first.min()) if len(first) else None,
            median_peak=float(gate.amax(1).median()),
            max_age=float(age.max()),nonfresh=int(old.sum()))


@torch.no_grad()
def measure(net,origin,n=16,train=False):
    device=next(net.parameters()).device
    pad=OwnerPad(device)
    names=story.invented(origin,n,"train" if train else "stress")
    lines=[story.SHOW[j%4].format(v) for j,v in enumerate(names)]
    surface=word_world.sheet(pad,lines,origin)
    sample=torch.as_tensor(story.ui.colour.SWATCH,device=device).float()/255.
    pigments=sample[torch.arange(n,device=device)%len(sample)]
    page=Swatch(*surface,pigments)
    b=w.initial(net,page)
    conditions=1 if train else len(CONDITIONS)
    state=net.initial(conditions*n)
    body=io.rest(b.body.cursor.repeat(conditions,1))
    result=[]
    # Isolate the cause by holding the physical path fixed for every
    # condition. This test measures proposals, not the resulting cursor.
    for j in range(word_world.FRAMES):
        obs,frame,_=pad.observe(page,b)
        on=j>=page.reveal
        expired=torch.where(on,(j-page.reveal+8).float()*.02,obs.age)
        fresh=obs.fresh&~on
        if train:
            view=obs._replace(age=expired,fresh=fresh)
        else:
            gray=torch.full_like(obs.pixels,.5)
            rgb=torch.cat((obs.pixels,obs.pixels,obs.pixels,gray))
            ages=torch.cat((expired,torch.zeros_like(expired),obs.age,expired))
            updated=torch.cat((fresh,fresh,obs.fresh,fresh))
            view=io.Observation(rgb,body.cursor,body.displacement,body.buttons,body.keys,
                                obs.elapsed.repeat(conditions),ages,updated)
        if hasattr(net,"observe_drive"):
            y,after,p,old=net.observe_drive(view,state)
        else:
            y,after,p=net.tick(view,state)
            old=y.drives[:,4]
        raw=io.propose(y,body)
        velocity=io.limited(io.speed(y.drives))
        write=(archive(after)!=archive(state)).flatten(1).any(1)
        # The age revision, if present, only changes the final motion
        # activation. Preserve its parent value in the timing log.
        result.append(torch.stack((y.drives[:,4],velocity.norm(dim=1),raw.move,
                raw.keys.bool().any(1),raw.buttons.bool().any(1)|(raw.wheel!=0),
                ~view.fresh,view.age,write,old),1))
        b=b._replace(t=b.t+1,previous=frame)
        state=after
    return torch.stack(result,1).cpu()


def audit(net,origin):
    x=measure(net,origin)
    values={k:brief(t) for k,t in zip(CONDITIONS,x.chunk(4),strict=True)}
    return dict(origin=origin,fields=FIELDS,summary=values,ticks=x.tolist())


def run(a):
    net,d=assembly.load(a.checkpoint,"cpu")
    assert isinstance(net,Hush)
    root=ck.private(a.name)
    root.mkdir(exist_ok=False)
    setup=dict(seed=net.core.seed,checkpoint=a.checkpoint,digest=fp(a.checkpoint),
             stage=d["config"]["stage"],device="cpu",os_input=False,usd=0,clamped_body=True)
    ck.record(root/"settings.json",dict(**setup,sources=ck.source(),at=now()))
    result=audit(net,FIRST)
    ck.record(root/"late_light.json",dict(**setup,**result))
    print({k:(v["raw"],v["first"],v["max_enable"],v["max_speed"],v["writes"])
           for k,v in result["summary"].items()},flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    run(p.parse_args())
