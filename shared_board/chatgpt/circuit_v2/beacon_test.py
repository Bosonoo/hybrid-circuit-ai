"""An actual obstructed header and a keyboard response in the 1280 x 720 simulator."""
import argparse
import gc
import random
from pathlib import Path
import string
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import atlas_test as atlas
import canvas_scene as desk
import checkpoint as ck
from fit_mature import parent_check
from folio_origin import lesson
import paper_window as w
from read_reply import analyse
from trainer import now
from turnkey import lessons
from visit_full import fp


CONDITIONS=("clear","covered","faint","missing","twin","foreign")
N=8
TICKS=160


def course(seed,offset=0):
    origin=24210037+5003*seed+offset
    skip=atlas.reserved()|{c[key] for c in atlas.names() for key in ("before","after")}
    skip.update(c["name"] for c in lessons())
    rng=random.Random(origin)
    rows=[]
    for i in range(N):
        role=atlas.w.ROLES[i%6]
        name=None
        while name is None or name in skip:
            name="".join(rng.choices(string.ascii_lowercase,k=4+i%4)).capitalize()
        skip.add(name)
        q,r=atlas.q.tell([name],role,(i//2)%2)[0]
        rows.append(dict(role=role,name=name,prompt="Q: "+q+"\nA: ",wanted=r))
    return origin,rows


def start(net,pad,arm,origin,rows):
    stage=pad.stage
    display=stage.lights
    raw=display.address
    shift=torch.where(display.place[:,:1]<640,215,-215)
    display.other.copy_(raw+shift if arm=="twin" else raw)
    theme=arm if arm in ("faint","foreign") else "base"
    screen=pad.image([r["prompt"] for r in rows],origin,arm=theme)
    if arm=="missing":
        screen.frame[:,:16,16:32]=screen.background[:,None,None]
    if arm in ("missing","twin","foreign"):
        screen=screen._replace(focus=torch.zeros_like(screen.focus))
    delta=torch.randint(0,16,(N,2),generator=torch.Generator().manual_seed(origin+29))
    delta=delta+torch.tensor([16,0]) if arm!="clear" else torch.tensor([66,70]).expand_as(delta)
    xy=display.place+delta.to(display.place)
    state=w.initial(net,screen)
    body=state.body._replace(cursor=(xy-stage.hand.place).to(state.body.cursor))
    assert torch.equal(stage.physical(body).cursor,xy)
    return state._replace(body=body),screen,delta


def trial(net,seed,device,origin,rows):
    stage=desk.Desktop(origin,N,device)
    pad=desk.Pad(stage)
    runner=desk.Pages(net,pad)
    for arm in CONDITIONS:
        state,screen,delta=start(net,pad,arm,origin,rows)
        count=int(screen.focus.sum())
        assert count==(N if arm in CONDITIONS[:3] else 0)
        peek=state._replace(t=screen.reveal)
        obs=pad.observe(screen,peek)[0]
        assert obs.pixels.shape==(N,3,720,1280) and obs.fresh.all()
        local,lens=net.observe_field(obs,state.live)
        registered=(lens[:,:2]==stage.lights.place).all(1)&(lens[:,5]>.5)
        # On a stale frame, previously measured lens location must persist.
        stale=obs._replace(fresh=obs.fresh&False)
        _,old=net.observe_field(stale,state.live._replace(lens=lens))
        assert torch.equal(old[:,:6],lens[:,:6])
        after,tape=runner.run(screen,state,TICKS)
        physics=stage.physical(after.body)
        assert torch.equal(physics.cursor,stage.physical(state.body).cursor)
        scores=analyse(pad,tape,[r["prompt"] for r in rows],[r["wanted"] for r in rows],count==0)
        for i,row in enumerate(scores):
            row.update(registered=bool(registered[i]),found=bool(lens[i,5]>.5),
                       cursor=delta[i].tolist(),held=bool(physics.keys[i].any() or physics.buttons[i].any()))
        print(seed,type(net).__name__,arm,sum(r["seen"] for r in scores),
              sum(r["complete"] for r in scores),flush=True)
        yield dict(arm=arm,rows=scores,stale=True,layouts=stage.address)


@torch.no_grad()
def run(args):
    torch.set_num_threads(1)
    seed=args.seed
    origin,rows=course(seed)
    out=ck.private(args.name)
    out.mkdir(exist_ok=False)
    settings=dict(seed=seed,device=args.device,origin=origin,ticks=TICKS,questions=rows,
                  tests=CONDITIONS,os_input=False,updates=0,usd=0.,at=now(),sources=ck.source())
    ck.record(out/"settings.json",settings)
    tests={}
    for step in ("halo","beacon"):
        started=time.perf_counter()
        path=f"v2{step}{seed}/deploy.pt"
        previous=parent_check(path,step+".json")
        lesson(previous,parent_check)
        net,data=assembly.load(path,args.device)
        assert net.core.seed==seed and data["config"]["stage"]=="rehearse_"+step
        reports=list(trial(net,seed,args.device,origin,rows))
        tests[step]=dict(checkpoint=path,sha256=fp(path),tests=reports,seconds=time.perf_counter()-started)
        ck.record(out/(step+".json"),tests[step])
        del net,data
        gc.collect()
        if args.device=="cuda":
            torch.cuda.empty_cache()
    ck.record(out/"done.json",dict(seed=seed,origin=origin,conditions=len(CONDITIONS)))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    cli.add_argument("--seed",type=int,choices=(1,2,3),required=True)
    cli.add_argument("--name",required=True)
    run(cli.parse_args())
