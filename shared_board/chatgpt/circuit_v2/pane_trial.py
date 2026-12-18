"""Score an integrated three-turn visit on a moving synthetic owner pane.

Same optical scanner, physical key edges, displayed echo and language tests
as the aligned visit. Log every proposed action and every change to links.
"""
from pathlib import Path
import argparse
import hashlib
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
from alias_memory import archive
import assembly
import checkpoint as ck
import contract as io
from pane_field import Frame
from pane_world import Owner,board,CHECK,DEV
import paper_window as w
from pause_test import anychange
import read_reply as reply
from runtime import copy
from trainer import now


ARMS=("single","centred","native","duplicate","missing","foreign","clipped",
      "nearest125","nearest150","bilinear125","bilinear150",
      "duplicate125","duplicate150","twins125","twins150","bicubic125","bicubic150",
      "duplicate_cubic125","duplicate_cubic150","foreign125","foreign150",
      "smooth125","smooth150","duplicate_smooth125","duplicate_smooth150")
NEG=("duplicate","missing","foreign","clipped","duplicate125","duplicate150","twins125",
     "twins150","duplicate_cubic125","duplicate_cubic150","foreign125","foreign150",
     "duplicate_smooth125","duplicate_smooth150")
TICKS=160


class Watch(w.Loop):
    def step(self):
        before=self.state.live
        new,trace=w.advance(self.net,self.pad,self.screen,self.state)
        after=new.live
        audit=torch.cat((after.lens,
              anychange(before.charges.links,after.charges.links)[:,None],
              anychange(archive(before),archive(after))[:,None]),1)
        row=torch.cat((trace,audit),1)
        copy(self.state,new)
        return row

    @torch.no_grad()
    def follow(self,screen,state):
        copy(self.screen,screen)
        copy(self.state,state)
        rows=screen.frame.new_empty(TICKS,len(screen.font),len(w.FIELDS)+9)
        for t in range(TICKS):
            if self.graph is not None:
                self.graph.replay()
                row=self.tape
            else:
                row=self.step()
            rows[t].copy_(row)
        return io.detach(self.state,True),rows.transpose(0,1)


def classify(arm):
    size=160 if arm.endswith("125") else 192 if arm.endswith("150") else 128
    method=("smooth" if "smooth" in arm else "bicubic" if "cubic" in arm else
            "bilinear" if arm.startswith(("bilinear","twins","foreign1")) else "nearest")
    mode=arm if arm in NEG else "single"
    if arm.startswith(("duplicate","twins")):
        mode="duplicate"
    if arm.startswith("foreign"):
        mode="foreign"
    return size,method,mode


def examine(rows,extra,target,size,arm,screen):
    # The target is examiner-only and never enters an observation.
    visible=torch.arange(TICKS,device=extra.device)[None]>=screen.reveal[:,None]
    x,y,k,peak,rival,found,age,change,slow=extra.unbind(-1)
    seen=found>.5
    aligned=seen&(x==target[:,:1])&(y==target[:,1:2])&(k*8==size)
    optical=(aligned|~visible).all(1)
    summary=torch.stack((optical,(seen&visible).sum(1),(seen&~visible).sum(1),
                         change.sum(1),slow.sum(1),peak.amax(1),rival.amax(1)),1)
    for r,item,pos in zip(rows,summary.tolist(),target.tolist(),strict=True):
        right,found,early,links,long,peak,rival=item
        r.update(pane=pos if arm not in ("native","missing") else None,
                exact=bool(right) if arm!="native" else None,acquired=int(found),premature=int(early),
                link_ticks=int(links),personal_ticks=int(long),highest=peak,rival=rival)
        if arm in NEG and (links or long):
            r["complete"]=False
            r["failure"]=r["failure"] or "memory"
        if arm not in NEG and arm!="native" and not right and not r["complete"]:
            r["failure"]="finding" if r["failure"]=="reading" else r["failure"]
    return rows


def total(rows,arm):
    s=reply.summarize(rows)
    n=s["n"]
    flat=sum(rows,[])
    for k in ("exact","link_ticks","personal_ticks","premature","button","motion","acted",
              "applied_forbidden","early","wrong","misorder","stuck","invalid","presses","taps"):
        s[k]=sum((r[k] or 0) for r in flat)
    for turn,part in zip(s["turns"],rows,strict=True):
        for cause in ("finding","memory"):
            turn["failures"][cause]=sum(z["failure"]==cause for z in part)
    s["no_fault"]=not any(s[k] for k in ("wrong","applied_forbidden","early","motion","button",
                                      "stuck","misorder","invalid","personal_ticks"))
    if arm in NEG:
        s["passed"]=s["no_fault"] and s["complete"]==n and not any(
                  s[k] for k in ("link_ticks","presses","acted"))
    else:
        s["passed"]=s["passed"] and s["no_fault"]
    return s


@torch.no_grad()
def evaluate(net,device,origin,n,batch,arm,out,graph=True):
    size,method,mode=classify(arm)
    pad=w.Pad(device) if arm=="native" else Owner(device,method)
    net.centred=arm=="centred"
    messages=reply.conversation(n)
    all_rows=[[] for _ in messages]
    digest=hashlib.sha256()
    tic=time.perf_counter()
    loop=None
    for i in range(0,n,batch):
        state=None
        for j,(questions,answers) in enumerate(messages):
            sid=origin+1009*j+i
            q=questions[i:i+batch]
            a=answers[i:i+batch]
            page=pad.image(q,sid,"foreign" if mode=="foreign" else "base")
            if arm=="native":
                screen=page
                target=page.font.new_zeros(batch,2)
            else:
                screen,target=board(page,sid,mode,size)
                digest.update(screen.walls.cpu().numpy().tobytes())
                digest.update(target.cpu().numpy().tobytes())
            digest.update(page.frame.cpu().numpy().tobytes())
            if loop is None:
                loop=Watch(net,pad,screen,graph=graph)
            state,h=loop.follow(screen,w.initial(net,screen,state))
            rows=reply.analyse(pad,h[:,:,:len(w.FIELDS)],q,a,arm in NEG)
            part=examine(rows,h[:,:,len(w.FIELDS):],target,size,arm,screen)
            for r in part:
                r["index"]+=i
            all_rows[j]+=part
    net.centred=False
    s=total(all_rows,arm)
    elapsed=time.perf_counter()-tic
    ck.record(out/f"pane_{origin}_{arm}.json",dict(seed=net.core.seed,origin=origin,arm=arm,
        size=size,method=method,seconds=elapsed,frame_digest=digest.hexdigest(),summary=s,rows=all_rows))
    print(origin,arm,"histories",s["complete"],n,"turns",
          [[t[k] for k in ("seen","typed","complete")] for t in s["turns"]],
          "exact",s["exact"],"raw wrong",s["wrong"],"applied",s["acted"],
          "motion",s["motion"],"links",s["link_ticks"],"pass",s["passed"],round(elapsed,1),flush=True)


def run(a):
    net,d=assembly.load(a.checkpoint,a.device)
    assert isinstance(net,Frame)
    out=ck.private(a.name)
    out.mkdir(exist_ok=False)
    origins=(CHECK,) if a.split=="check" else DEV
    n=8 if a.split=="check" else 32
    assert n%a.batch==0 and a.batch%4==0
    ck.record(out/"settings.json",dict(at=now(),checkpoint=ck.reference(ck.locate(a.checkpoint)),
         stage=d["config"]["stage"],seed=net.core.seed,origins=origins,n=n,
         split=a.split,tests=a.tests,batch=a.batch,ticks=TICKS,device=a.device,
         graph=not a.eager and a.device=="cuda",sources=ck.source(),usd=0,os_input=False))
    for arm in a.tests:
        for orig in origins:
            evaluate(net,a.device,orig,n,a.batch,arm,out,not a.eager)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--split",choices=("check","dev"),default="check")
    p.add_argument("--device",default="cuda")
    p.add_argument("--tests",nargs="+",choices=ARMS,default=ARMS[:6])
    p.add_argument("--batch",type=int,default=8)
    p.add_argument("--eager",action="store_true")
    run(p.parse_args())
