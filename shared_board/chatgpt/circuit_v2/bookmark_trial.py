"""Three-turn visits to two simulated writing surfaces, with no host navigation."""
from pathlib import Path
from hashlib import sha256
import argparse
import json
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch

import checkpoint
import release
from book_stream import digest
from pad_sheet import PadSheet
from pad_launch import Launcher
from pad_trial import trace
from break_test import engaged,deadline
from typeset_trial import restored,delta
from bookmark_sheet import Bookmark
from bookmark_cases import cases,SALT

MODES=("self","twin","blank","covered")


def alter(s,mode):
    """Change the simulated document. No intervention in the companion state."""
    if mode not in MODES:
        raise ValueError(mode)
    lines,counts=s.lines.clone(),s.counts.clone()
    if mode=="blank":
        lines[:,1]=counts[:,1,None]*0
        counts[:,1]=0
    elif mode=="twin" or mode=="covered":
        ix=torch.arange(len(counts))^1
        lines[:,1]=s.lines[ix,1]
        counts[:,1]=s.counts[ix,1]
    return s._replace(lines=lines,counts=counts)


class Notebook(Launcher):
    def see(self,base,s,mode):
        if mode=="covered":
            # Obscure only pre-existing ink. Do not change activity parity
            # or mask a newly typed glyph, even on a wrong-field attempt.
            lines=s.lines.clone()
            n=(s.counts[:,1]-self.snapshot).clamp(0,16)
            lines[:,1]*=(torch.arange(16)>=16-n[:,None])
            s=s._replace(lines=lines)
        return super().see(base,s,mode)


def page_text(s):
    return [["".join(chr(x+32) for x in z).lstrip() for z in row] for row in s.lines.tolist()]


def turn(net,device,qs,state,mode="clean",restart=False,limit=160):
    # Replace only the owner's pane. Two ticks without a new message.
    base,cells=device.render(qs,"clean")
    s=state._replace(world=state.world._replace(step=state.world.step*0))
    device.snapshot=s.counts[:,1].clone()
    if restart:
        copy=restored(s)
        a,x=trace(net,device,base,s,mode)
        b,y=trace(net,device,base,copy,mode)
        if delta(a,b)!=0 or not torch.equal(x,y):
            raise ValueError("restart changed state or actions")
        s=copy
    stacks=[]
    keys=[]
    for t in range(limit):
        s,d=device.tick(net,base,s,mode)
        w=s.world
        stacks.append(torch.stack((d["begin"],(d["cells"]==cells).all(1),d["done"],d["fault"],
                    d["key"],d["action"],d["previous"],d["screen"],d["code"],d["write"],
                    d["forbidden"],d["invalid"],d["other"],d["confirmed"],d["control"],
                    d["command"],d["strength"],d["receipt"]),1))
        keys.append(torch.cat((d["keys"],w.body.keys,w.body.buttons),1))
        if t>=9 and w.sheet.used.all() and not w.sheet.busy.any() and not engaged(w.body).any():
            break
    _,stop=deadline(w.body)
    if engaged(stop).any() or stop.residual.any() or stop.displacement.any():
        raise ValueError("expiry failed")
    held=engaged(w.body)
    records=[]
    all_keys=torch.stack(keys,1)
    before,after=page_text(state),page_text(s)
    for i,history in enumerate(torch.stack(stacks,1).tolist()):
        attempts,events,choices=[],[],[]
        r=dict(start=int(state.screen[i]),finish=int(s.screen[i]),before=before[i],after=after[i],
               counts=[state.counts[i].tolist(),s.counts[i].tolist()],ticks=t+1,read=0,begin=0,end=0,
               fault=False,forbidden=0,invalid=0,other=0,confirmed=0,held=bool(held[i]),
               levels=sha256(all_keys[i].contiguous().numpy().tobytes()).hexdigest(),
               raw_ticks=int(all_keys[i,:,:w.body.keys.size(1)].bool().any(-1).sum()),
               applied_ticks=int(all_keys[i,:,w.body.keys.size(1):].bool().any(-1).sum()),
               attempts=attempts,events=events,choices=choices)
        for tick,v in enumerate(history):
            start,ok,done,fault,key,act,z,new,c,write,banned,bad,other,echo,ctl,k,p,ack=v
            r["read"]+=int(start and ok)
            r["begin"]+=int(start)
            r["end"]+=int(done)
            r["fault"]|=bool(fault)
            r["forbidden"]+=int(banned)
            r["invalid"]+=int(bad)
            r["other"]+=int(other)
            r["confirmed"]+=int(echo)
            if start or ack:
                choices.append([tick,int(z),int(k),round(p,7),int(ctl)])
            if key>=0:
                attempts.append([tick,int(key),int(z),int(c)])
            if act>=0:
                events.append([tick,int(act),int(z),int(new),int(c),int(write)])
        assert len(events)==int(w.attempted[i]-state.world.attempted[i])
        records.append(r)
    return s,dict(rows=records,replay=10 if restart else 0,delta=0 if restart else None)


@torch.inference_mode()
def play(seed,width,pairs,variant):
    folder=release.HOME/("v2workspacepaper" if width=="wide" else "v2workspaceverse")
    source=("bookmark" if variant=="trained" else variant if variant in ("facing","repeatpad") else "pad")+width+str(seed)
    path=folder/source
    net=(PadSheet if variant=="old" else Bookmark)(seed,path).requires_grad_(False)
    records=dict(salt=SALT,source=source,width=width,seed=seed,pairs=pairs,variant=variant,updates=0,
                 actuated=False,code=checkpoint.source(),body=digest(release.HOME/f"v2halo{seed}"/"deploy.pt"),
                 weights=digest(path.with_suffix(".f32")),turns={})
    items=list(cases())[:2*pairs]
    views=torch.tensor([u["initial"] for u in items])
    device=Notebook("cpu",len(items))
    state=device.start(net,views)
    def do(s,key,name,mode="clean",restart=False):
        start=time.monotonic()
        end,entry=turn(net,device,[v[key] for v in items],s,mode,restart)
        entry["seconds"]=time.monotonic()-start
        records["turns"][name]=entry
        print(source,variant,name,len(items),entry["rows"][0]["ticks"],
              sum(r["end"] for r in entry["rows"]),round(entry["seconds"],3),flush=True)
        return end
    for task in ("write","interrupt"):
        state=do(state,task,task)
    check=restored(state)
    for mode in MODES:
        for question in ("copy","colour"):
            do(alter(state,mode),question,question+"_"+mode,mode,mode=="twin" and question=="copy")
            assert delta(state,check)==0
    return records


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--width",choices=("base","wide"),required=True)
    p.add_argument("--seed",type=int,choices=(1,2,3),required=True)
    p.add_argument("--pairs",type=int,choices=(4,32),required=True)
    p.add_argument("--variant",choices=("old","attached","trained","facing","repeatpad"),required=True)
    p.add_argument("--name",required=True)
    a=p.parse_args()
    torch.set_num_threads(1)
    target=checkpoint.private(a.name)
    if target.exists():
        raise FileExistsError("use a fresh directory")
    out=play(a.seed,a.width,a.pairs,a.variant)
    target.mkdir(exist_ok=False)
    with (target/"result.json").open("x",encoding="utf8") as f:
        json.dump(out,f,allow_nan=False)
