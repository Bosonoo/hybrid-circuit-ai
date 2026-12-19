"""Unaided physical and direct comparisons on a simulated two-page device."""
from pathlib import Path
import argparse
import json
from hashlib import sha256
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import contract as io
import checkpoint
import release
from pad_sheet import PadSheet,PHYSICAL,optical,special,votes
from pad_launch import Launcher,buttons,TAB,ENTER,ESC
from typeset_trial import restored,delta
from book_stream import digest
from book_pad import TAB as FIRST
from pad_cases import SALT,examples,WAITS
from break_test import deadline,engaged


def prompts(pairs,block):
    a=[]
    for j in range(4*block,min(pairs,4*block+4)):
        for x in examples()[j][0]:
            for z in range(4):
                a.append((x,z))
    if block==0:
        for v in WAITS:
            a.extend((v,z) for z in range(4))
    return [q for q,z in a],torch.tensor([z for q,z in a])


def direct(net,device,qs,views,mode):
    # A separate ablation bypasses the printed question and learned typing
    # electrodes. Every special decision still comes from the same circuit.
    s=device.start(net,views)
    w=s.world
    unit=torch.tensor([2])
    s=s._replace(world=w._replace(step=w.step+unit))
    base,cells=device.render(qs,"clean")
    z=views.clone()
    light=optical(device.see(base,s,mode)[0].pixels[:,0])
    ix=device.rows
    state,piece,power=net.begin_message(s.world.sheet,ix,cells,light)
    traces=[[] for _ in qs]
    active=torch.ones_like(z).bool()
    for _ in range(48):
        ctl=special(piece)
        invalid=(piece<3)|(piece==7)|((piece>=8)&(net.lengths[piece]==0))
        for i in active.nonzero().flatten().tolist():
            traces[i].append((int(piece[i]),int(z[i]),round(float(power[i]),7)))
        active=active&(piece!=3)&~invalid&(~ctl|(power>=.65))
        if not active.any():
            break
        key=piece.new_tensor(PHYSICAL)[(piece-FIRST).clamp(0,2)]
        z,drop=buttons(z,torch.where(active&ctl,key,-1),~s.dropped&(mode=="miss"))
        s=s._replace(screen=z,dropped=s.dropped|drop)
        light=optical(device.see(base,s,mode)[0].pixels[:,0])
        state,piece,power=net.consume(state,piece,power,active,light)
    return traces


def trace(net,device,panel,initial,mode,steps=10):
    state=initial
    cmds=[]
    for _ in range(steps):
        state,d=device.tick(net,panel,state,mode)
        cmds.append(torch.cat((d["keys"],state.screen[:,None],state.world.body.buttons),1))
    return state,torch.stack(cmds)


def physical(net,device,qs,views,mode,restart):
    base,cells=device.render(qs,"clean")
    state=device.start(net,views)
    history=[]
    replay=0
    compared=False
    held_before=[]
    for tick in range(260):
        if restart and tick==4:
            before=state
            copy=restored(before)
            x,u=trace(net,device,base,before,mode)
            y,v=trace(net,device,base,copy,mode)
            replay=delta(x,y)
            if replay!=0 or not torch.equal(u,v):
                raise ValueError("diverged after restore")
            compared=True
            state=copy
        state,d=device.tick(net,base,state,mode)
        w=state.world
        # Exercise a stopped process on a copy of the actual held levels.
        if not held_before and engaged(w.body).any():
            held_before=[int(engaged(w.body).sum())]
            _,stopped=deadline(w.body)
            if engaged(stopped).any() or stopped.displacement.any() or stopped.residual.any():
                raise ValueError("stop failed")
        values=[d["begin"],(d["cells"]==cells).all(1),d["done"],d["fault"],d["key"],d["action"],
                d["code"],d["previous"],d["screen"],d["write"],d["dropped"],d["invalid"],
                d["other"],d["forbidden"],d["confirmed"],d["command"],d["strength"],d["control"]]
        history.append((torch.stack(values,1),d["keys"]))
        if tick>=9 and w.sheet.used.all() and not w.sheet.busy.any() and not engaged(w.body).any():
            break
    hold=engaged(state.world.body)
    _,stopped=deadline(state.world.body)
    if engaged(stopped).any() or stopped.displacement.any() or stopped.residual.any():
        raise ValueError("expiry failed")
    results=[]
    stack=torch.stack([r[0] for r in history]).transpose(0,1)
    keys=torch.stack([r[1] for r in history]).transpose(0,1)
    for i,row in enumerate(stack.tolist()):
        events=[]
        attempts=[]
        chat=["",""]
        r=dict(read=False,end=False,fault=False,forbidden=0,invalid=0,other=0,confirmed=0,
               start=int(views[i]),screen=int(state.screen[i]),dropped=bool(state.dropped[i]),
               held=bool(hold[i]),attempts=attempts,events=events,ticks=tick+1,text=chat,
               levels=sha256(keys[i].contiguous().numpy().tobytes()).hexdigest(),stuck=False)
        for t,(begin,read,end,fault,key,action,char,z,after,write,miss,bad,other,denied,ok,command,strength,ctl) in enumerate(row):
            if begin:
                r["read"]=bool(read)
                r["first"]=[int(command),round(strength,7)]
            r["end"]|=bool(end)
            r["fault"]|=bool(fault)
            r["forbidden"]+=int(denied)
            r["invalid"]+=int(bad)
            r["other"]+=int(other)
            r["confirmed"]+=int(ok)
            if key>=0:
                attempts.append([t,int(key),int(z),int(char)])
            if action>=0:
                events.append([t,int(action),int(z),int(after),int(char),bool(miss)])
            if write:
                chat[int(z)%2]+=chr(int(char)+32)
        assert len(events)==int(state.world.attempted[i])
        assert [len(t) for t in chat]==state.counts[i].tolist()
        results.append(r)
    return dict(rows=results,replay=compared,delta=replay,held_stop=sum(held_before),guard_failed=0)


@torch.inference_mode()
def handle(seed,width,pairs,methods,model='pad'):
    from bookmark_sheet import Bookmark
    if model not in ("pad","bookmark","facing","repeatpad"):
        raise ValueError('wrong test')
    where="v2workspace"+("paper" if width=="wide" else "verse")
    src=release.HOME/where/f"{model}{width}{seed}"
    net=(PadSheet if model=='pad' else Bookmark)(seed,src).requires_grad_(False)
    output=dict(model=model,seed=seed,width=width,pairs=pairs,salt=SALT,os_input=False,updates=0,
                body=digest(release.HOME/f"v2halo{seed}"/"deploy.pt"),language=digest(src.with_suffix(".f32")),
                code=checkpoint.source(),blocks=[])
    for block in range(pairs//4):
        qs,views=prompts(pairs,block)
        deck=Launcher("cpu",len(qs))
        for mode in methods:
            begin=time.monotonic()
            ctrl=direct(net,deck,qs,views,mode)
            result=physical(net,deck,qs,views,mode,mode=="clean" and block==0)
            output["blocks"].append(dict(block=block,mode=mode,fast=ctrl,seconds=time.monotonic()-begin,**result))
            print(seed,width,block,mode,sum(r["end"] for r in result["rows"]),
                  len(qs),round(time.monotonic()-begin,2),flush=True)
    return output


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--seed",type=int,choices=(1,2,3),required=True)
    cli.add_argument("--width",choices=("base","wide"),required=True)
    cli.add_argument("--pairs",type=int,choices=(4,32),required=True)
    cli.add_argument("--modes",choices=["clean","erased","exchange","miss"],nargs="+",
                     default=["clean","erased","exchange","miss"])
    cli.add_argument("--name",required=True)
    cli.add_argument("--model",choices=("pad","bookmark","facing","repeatpad"),default="pad")
    args=cli.parse_args()
    torch.set_num_threads(1)
    target=checkpoint.private(args.name)
    if target.exists():
        raise FileExistsError("trial exists")
    result=handle(args.seed,args.width,args.pairs,args.modes,args.model)
    target.mkdir(exist_ok=False)
    with (target/"result.json").open("x",encoding="utf8") as f:
        json.dump(result,f,allow_nan=False)
