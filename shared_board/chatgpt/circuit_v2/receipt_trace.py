"""Unscored audit of returned application light and language feedback."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import assembly
import contract as io
import checkpoint as ck
from trainer import now
from mirror import region,contrast,optical
from mirror_visits import CHECK
from read_reply import conversation
import mirror_window as ui
from paper_window import Pad
from visit_full import fp


@torch.no_grad()
def motor(a):
    import ktask
    import scribe_window as sw
    from scribe import banner,found
    net,d=assembly.load(a.checkpoint,"cpu")
    pad=Pad("cpu")
    cases=ktask.subjects(5400019)
    sheet=sw.book(pad,cases,5400019,"stale")
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    ck.record(folder/"settings.json",dict(at=now(),sources=ck.source(),origin=5400019,mode="stale",
                   n=len(cases),seed=net.core.seed,checkpoint=a.checkpoint,digest=fp(a.checkpoint),
                   ticks=a.ticks,usd=0,os_input=False))
    s=ui.begin(net,sheet)
    details=[]
    for t in range(a.ticks):
        obs,frame,allowed=sw.observe(pad,sheet,s)
        sign=found(banner(frame),net.source_mark)[:,0]
        prior=s.live.scribe.abs().sum(1)>0
        s,audit=sw.perform(net,pad,sheet,s)
        moves=audit[:,sw.FIELDS.index("move")].bool()
        pressed=audit[:,sw.FIELDS.index("press")].bool()
        details.append(dict(t=t,moves=int(moves.sum()),press=int(pressed.sum()),
                sign=int((sign&moves).sum()),prior=int((prior&moves).sum()),
                visible=int(((t>=sheet.reveal)&moves).sum()),fresh=int(obs.fresh.sum()),
                allowed=int(allowed.sum()),indices=moves.nonzero()[:,0].tolist()))
    ck.record(folder/"motor.json",dict(rows=details))
    print(a.name,sum(x["moves"] for x in details),sum(x["sign"] for x in details),
          [(x["t"],x["moves"],x["visible"]) for x in details if x["moves"]])


@torch.no_grad()
def inspect(a):
    net,d=assembly.load(a.checkpoint,"cpu")
    pad=Pad("cpu")
    deck=conversation(a.count)
    codes=ui.palette(pad)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    meta=dict(seed=net.core.seed,stage=d["config"]["stage"],checkpoint=a.checkpoint,digest=fp(a.checkpoint),
            device="cpu",origin=a.origin,n=a.count,index=a.index,turn=a.turn,ticks=a.ticks,modes=a.modes,
            at=now(),sources=ck.source(),usd=0,os_input=False)
    ck.record(folder/"settings.json",meta)
    for mode in a.modes:
        s=None
        i=a.index
        rows=[]
        for j,(text,answer) in enumerate(deck[:a.turn+1]):
            screen=ui.sheet(pad,text,a.origin+j*2017,mode,codes)
            s=ui.begin(net,screen,s)
            for t in range(a.ticks if j==a.turn else 160):
                prev=s
                s,tape=ui.step(net,pad,screen,s)
                if j!=a.turn:
                    continue
                x=dict(zip(ui.EVENTS,tape[i].tolist(),strict=True))
                live=prev.live
                obs=ui.observe(pad,screen,prev)[0]
                light=obs.pixels[:,0]
                state=live.mirror
                position=state[:,1:2]
                key=net.key_read(obs.keys)
                pending=state[:,4:]
                asked=torch.where(pending.amax(1,keepdim=True)>.5,pending,key)
                sense=optical(net,region(light,position),region(light,position+1.),
                           contrast(light)[:,None],asked,obs.fresh[:,None])
                evidence=net.confirmation(sense)[0].softmax(1)
                row=dict(t=t,field=int(prev.position[i]),expected=int(position[i]),live=int(state[i,0]),
                    latched=int(pending[i].argmax()),key=int(key[i].argmax()),input=asked[i].argmax().item(),
                    speaking=int(live.speak[i]),present=int(obs.fresh[i]),
                    down=int((obs.keys[i,:io.K]>live.held[i,3:3+io.K]).any()),
                    bar=float(sense[i,0]),ahead=float(sense[i,1]),agrees=int(sense[i,2]),
                    response=int(evidence[i].argmax()),maximum=float(evidence[i].max()),
                    chosen=int(x["choice"]),sent=int(x["feedback"]),heard=int(x["heard"]),
                    delivered=int(x["letter"] if x["delivered"] else -1),wrong=int(x["mistake"]),
                    back=int(x["back"]),enabled=int(x["supported"]),requested=int(x["request"]),
                    shift=int(s.body.keys[i,io.K]),prior_shift=int(obs.keys[i,io.K]),order=int(x["order"]),
                    released=int(not x["applied"]),late=int(x["late"]),next=int(s.live.mirror[i,1]))
                rows.append(row)
        end=int(s.position[i])
        seen="".join(chr(c+32) for c in s.echo[i,:end].tolist())
        ck.record(folder/("receipt_"+mode+".json"),
                  dict(mode=mode,wanted=answer[i],seen=seen,events=rows,where=int(screen.when[i])))
        print(a.name,mode,int(screen.when[i]),answer[i],seen)
        for r in rows:
            if r["late"] or not r["present"] or r["latched"] or r["field"]-r["expected"]>1:
                print(r)
                if r["field"]-r["expected"]>1:
                    break


if __name__=="__main__":
    cli=argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--name",required=True)
    cli.add_argument("--index",type=int,default=7)
    cli.add_argument("--turn",type=int,default=0)
    cli.add_argument("--count",type=int,default=8)
    cli.add_argument("--origin",type=int,default=CHECK)
    cli.add_argument("--ticks",type=int,default=160)
    cli.add_argument("--modes",choices=ui.MODES,nargs="+",default=["clean","late"])
    cli.add_argument("--motor",action="store_true")
    a=cli.parse_args()
    (motor if a.motor else inspect)(a)
