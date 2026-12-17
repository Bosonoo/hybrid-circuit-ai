"""Visit real mistakes from the stationary-dot experiment, then train only on
their electrical observations. A lesson never teleports or steers the cursor.
"""
import argparse
from dataclasses import asdict
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import torch.nn.functional as F

import assembly
import checkpoint as ck
from colour_life import optical
import colour_world as env
import contract as io
import ink_board as paper
import ink_test
import paper_window as w
from pen import Pen
import surface as ui
from trainer import now
from turn import Turn
from visit_full import write,read,fp
import word_world as words

GROUPS=8
N=16
FIRST=11150041


def setting(seed):
    return io.Config(seed=seed,batch=4*N,ticks=330,lr=.005,stage="rehearse_pen",horizon=250,device="cpu")


@torch.no_grad()
def collect(net,folder,cfg,checkpoint):
    pad=w.Pad("cpu")
    chunks=[]
    state=None
    reader=None
    logs=[]
    start=time.perf_counter()
    for j in range(GROUPS):
        origin=FIRST+1009*j+cfg.seed
        cards,text,task,board,sign,want,modes=ink_test.materials(pad,origin,N,ink_test.RULES[0])
        if state is None:
            state=ui.start(net,task)
            reader=w.Loop(net,pad,cards[0])
        records=[]
        taps=0
        for i,card in enumerate(cards):
            before=w.initial(net,card,state)
            assert before.live is state.live and before.body is state.body
            state,tape=reader.run(card,before,words.FRAMES)
            records.append(optical(pad,tape,text[i]))
            if i<2:
                obs=env.teach(state.body,sign*(1-2*i))
                out,live,_=net.tick(obs,state.live)
                raw=io.propose(out,state.body)
                taps+=int((raw.move|raw.buttons.bool().any(1)|raw.keys.bool().any(1)|(raw.wheel!=0.)).sum())
                state=state._replace(live=live,body=io.apply(state.body,raw))
        start_live=paper.blank(state)
        assert start_live.live is state.live and start_live.body is state.body
        state=start_live
        screen=[]
        intent=[]
        pressure=[]
        distances=[]
        # Sample spatial current only for the paired diagnostic. The first
        # estimator sees only the actual 404 final-layer voltages.
        for step in range(ink_test.STEPS):
            initial=state
            state,row=paper.tick(net,board,state)
            eligible=(initial.body.buttons[:,0]>0)&~row.lost
            delta=task.screen.target[:,1]-initial.body.cursor
            dist=delta.norm(dim=-1)
            active=eligible&(dist>3.)
            if active.any():
                top=state.live.charges.v4[active]
                # These optical differences are computed only from the same
                # sampled centre, never from the hidden destination.
                local=(state.live.retina.centre-initial.body.cursor)[active]
                screen.append(torch.cat((top,local),1))
                intent.append(F.normalize(delta[active],dim=1))
                distances.append(dist[active])
            pressure.append(torch.stack((row.raw,row.applied,row.blocked,row.other),1))
        if screen:
            chunks.append((torch.cat(screen),torch.cat(intent),torch.cat(distances)))
        buttons=torch.stack(pressure,1).sum((0,1)).tolist()
        exact=sum(all(q[k]["read"] for q in records) for k in range(cfg.batch))
        log=dict(group=j,origin=origin,steps=cfg.ticks,layouts=N,n=cfg.batch,
            exact=exact,targets=sum(len(t) for t in intent),
            watch=sum(int(r["event"]) for rows in records for r in rows)+taps,
            held=buttons[1],proposed=buttons[0],blocked=buttons[2],other=buttons[3],
            ink=int(state.canvas.sum()),seconds=time.perf_counter()-start)
        logs.append(log)
        ck.log(folder/"observations.jsonl",log)
        print(j,exact,log["targets"],log["ink"],round(log["seconds"],1),flush=True)
    collected=[torch.cat(x) for x in zip(*chunks,strict=True)]
    assert len(collected[0])>100 and collected[0].shape[1]==406
    archive=dict(seed=cfg.seed,observations=collected[0],intent=collected[1],distances=collected[2],
          ctx=state._asdict(),scene=board._asdict(),random=ck.rng(cfg.device),config=asdict(cfg),sources=ck.source(),
          checkpoint=checkpoint,digest=fp(checkpoint),logs=logs,elapsed=time.perf_counter()-start)
    return write(folder,"practice",archive)


def solve(net,x,y,folder,rate):
    params=list(net.tip.parameters())
    opt=torch.optim.Adam(params,lr=rate,foreach=False)
    sched=torch.optim.lr_scheduler.LambdaLR(opt,lambda _:1.)
    status=[]
    start=time.perf_counter()
    for j in range(1,251):
        opt.zero_grad(set_to_none=True)
        pred=net.tip(x)
        loss=F.mse_loss(pred,y)
        loss.backward()
        grad=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
        opt.step()
        sched.step()
        if j in (1,10,25,50,100,150,200,250):
            with torch.no_grad():
                est=net.tip(x)
                gap=torch.rad2deg(F.cosine_similarity(est,y).clamp(-1,1).acos())
                log=dict(step=j,grad=float(grad),loss=float(loss.detach()),
                     mean_angle=float(gap.mean()),over10=int((gap>10.).sum()),n=len(y),
                     elapsed=time.perf_counter()-start)
            status.append(log)
            ck.log(folder/"steps.jsonl",log)
    return opt,sched,status


def fit(a):
    start=time.perf_counter()
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    net,d=assembly.load(a.checkpoint,"cpu")
    assert type(net) is Turn
    cfg=setting(net.core.seed)
    ck.record(folder/"settings.json",dict(seed=cfg.seed,checkpoint=a.checkpoint,stage=cfg.stage,
        config=asdict(cfg),first=1,last=250,os_input=False,at=now(),device=cfg.device,
        sources=ck.source(),extra="endpoint heading at each visited held position",usd=0))
    cache=collect(net,folder,cfg,a.checkpoint) if not a.reuse else a.reuse
    record=read(cache,"cpu")
    assert record["config"]==asdict(cfg) and record["checkpoint"]==a.checkpoint
    assert fp(a.checkpoint)==record["digest"]
    for name in ("ink_test","ink_board","weave","turn","contract","pen_fit"):
        key=name+".py"
        assert record["sources"][key]==ck.source()[key]
    ck.restore(record["random"],cfg.device)
    target=Pen(cfg.seed).eval()
    errors=target.load_state_dict(net.state_dict(),strict=False)
    assert set(errors.missing_keys)=={"tip.weight","tip.bias"} and not errors.unexpected_keys
    target.core.refresh()
    target.requires_grad_(False)
    target.tip.requires_grad_(True)
    count=sum(p.numel() for p in target.parameters() if p.requires_grad)
    assert count==810
    y=record["intent"]
    x=2.*record["observations"][:,:404]-1.
    opt,sched,status=solve(target,x,y,folder,cfg.lr)
    for k,v in net.state_dict().items():
        assert torch.equal(v,target.state_dict()[k]),k
    path=ck.save(folder,target,opt,sched,record["ctx"],record["scene"],cfg,250,ck.source(),
                 dict(parent=a.checkpoint,observations=cache,digest=fp(cache),updates=status))
    pt=ck.reference(path)
    after,other=assembly.load(pt,cfg.device)
    assert ck.differences(after.state_dict(),target.state_dict())==0.
    assert ck.differences(other["ctx"],record["ctx"])==0.
    assert ck.differences(other["scene"],record["scene"])==0.
    assert other["stream_position"]==cfg.ticks*GROUPS
    data=dict(seed=cfg.seed,stage=cfg.stage,through=250,step=250,checkpoint=pt,verified=True,n=len(x),
        archived=cache,fitted=count,episodes=cfg.batch*GROUPS,layouts=N*GROUPS,
        per_stream=other["stream_position"],exposure=cfg.batch*GROUPS*cfg.ticks,
        elapsed=time.perf_counter()-start,seconds=record["elapsed"],first=status[0],last=status[-1],
        dimensions=target.dimensions(target.initial(1)),usd=0)
    ck.record(folder/"summary.json",data)
    print(pt,data["n"],data["last"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--reuse")
    fit(p.parse_args())
