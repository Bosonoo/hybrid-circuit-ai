"""Frozen replays of two missed contacts, including a training-free optical fork.

The live policy gets only its regular light and body observation. Examiner
references are constructed after all steps have completed.
"""
import argparse
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import torch

import assembly
from arrive import offset,confidence
import canvas_life as wide
import canvas_scene as desktop
import checkpoint as ck
from desk import currents
import desk_ui
from dial import contacts
import dial_world
from duet import D
from house_grade import references
from hue_test import Visit
from mail_hand import BOTTOM
import mail_ui
import mail_world
from mid_test import load_live
from open_story import stories,Live,Return,Stitch,Focus,Timed,Loaded
from pause_test import candidate,use_pane
import pause_world as world
from pending import evidence
from runtime import copy
from trainer import now
from visit_full import TOTAL,fp
from visor import isolate


ORIGIN=15331517
SOURCE={"land":"v2muralland3checkdescribejoin","mail":"v2mailback3check"}
FIELDS=("x","y","view","side","left","right","dx","dy","phase","trx","try",
        "track_x","track_y","contact_x","contact_y","active","arrival","prime","prime_before",
        "resume","entry","back_x","back_y","speed","test_left","test_prime",
        "f0","f1","f2","f3","f4","f5","f6","f7")


def record(net,st,new,t,alternative,alt_prime):
    live=new.live
    old=st.live
    rail=live.slow.flatten(1)
    area=currents(live)[5]
    on=(old.arm.routing>.5)&(area>.5)
    normal=offset(net,live)
    actual=net.arrival_error(live)
    def col(v):
        return v.reshape(len(t.after),-1)
    z=torch.cat([col(x) for x in (t.after,t.window,t.side,t.pressure,t.right_level,new.body.displacement,
            rail[:,D+5:D+6],rail[:,D+3:D+5],normal,actual,on,confidence(actual,net.arrival),
            live.priming[:,:1],old.priming[:,:1],live.pause.resumed,live.stitch[:,:3],t.speed,
            alternative,alt_prime,live.arm.features)],1)
    assert z.shape[1]==len(FIELDS)
    return z


class Trace(desk_ui.Loop):
    def __init__(self,net,stage,board,st,tray):
        self.stage=stage
        self.tray=tray
        if tray is not None:
            self.course=dial_world.reset(tray)
            self.stop=torch.zeros_like(tray.start,dtype=torch.bool)
            self.drop=self.stop.clone()
        super().__init__(net,board,st)

    def step(self):
        if self.tray is None:
            after,event,_=desktop.tick(self.net,self.stage,self.b,self.s)
            other=event.pressure
            prime=after.live.priming[:,:1]
        else:
            obs=mail_ui.observe(self.b,self.s,self.tray,self.course)
            _,rim=contacts(obs.pixels[:,:,BOTTOM:],self.net.inbox)
            _,seen,_,_=evidence(obs,self.s.live)
            # This alternative proposal is discarded. It never enters the
            # original path, the device, or subsequent pressure.
            q,alternative,_=self.net.tick(isolate(obs,seen,rim),self.s.live)
            other=q.pressure[:,0]
            prime=alternative.priming[:,:1]
            after,k,done,event,_=mail_ui.advance(self.net,self.b,self.s,self.tray,
                                                  self.course,self.stop,self.drop)
            copy(self.course,k)
            self.stop.copy_(done)
        rows=record(self.net,self.s,after,event,other,prime)
        copy(self.s,after)
        return rows

    def measure(self,board,st,length):
        copy(self.b,board)
        copy(self.s,st)
        if self.tray is not None:
            copy(self.course,dial_world.reset(self.tray))
            self.stop.zero_()
        out=[]
        for _ in range(length):
            if self.graph is None:
                data=self.step()
            else:
                self.graph.replay()
                data=self.trace
            out.append(data.clone())
        return torch.stack(out,1).cpu().numpy()


def audit(raw,reference,base):
    cases=[]
    for row in reference["examples"]:
        idx=row["id"]-base
        if not 0<=idx<len(raw):
            continue
        r=raw[idx]
        n=len(r)
        surface=np.array_equal(r[:,2],np.array(row["view"][:n]))
        action=np.array_equal(r[:,3],np.array(row["levels"][:n]))
        gap=float(np.abs(r[:,:2]-np.array(row["xy"][:n])).max())
        pressure=float(np.abs(r[:,4:6]-np.array(row["fingers"][:n])).max())
        cases.append(dict(index=row["id"],surface=surface,action=action,cursor=gap,
                    pressure=pressure,matched=surface and action and max(gap,pressure)<=.001))
    ok=len(cases)>=2 and all(r["matched"] for r in cases)
    return dict(valid=ok,cases=cases)


def readout(labels,reference,raw,base,kind):
    records=[]
    for i,row in enumerate(raw,base):
        original=reference["rows"][i]
        if kind=="land":
            times=original["ink"]["down"]
            anchor=np.array(original["ink"]["anchor"])
            ref=references(tuple(labels[i%len(labels)]["parts"]))
            sample=[(m,j,t) for m,j in enumerate(times) for t in range(max(0,j-3),min(j+4,len(row)))]
        else:
            sample=[(-1,-1,t) for t in (0,4,20,31,50,55,61,76,91,95) if i<16]
        for index,down,t in sample:
            values=dict(zip(FIELDS,map(float,row[t]),strict=True))
            if kind=="land":
                target=anchor+ref[index][0]
                cursor=row[t,:2]-row[t,6:8]
                measured=row[t,9:11]
                values.update(ideal=target.tolist(),real=float(np.linalg.norm(row[t,:2]-target)),
                    actual_before=float(np.linalg.norm(cursor-target)),
                    displacement_error=float(np.linalg.norm(cursor-anchor-measured)),
                    normal_error=float(np.linalg.norm(row[t,11:13])),
                    reference_error=float(np.linalg.norm(row[t,13:15])),
                    bias=float(np.linalg.norm(row[t,13:15]+cursor-target)))
            records.append(dict(index=i,stroke=index,tick=t,down=down,**values))
    return records


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    joined=SOURCE[a.study]
    is_large=a.study=="land"
    steps=560 if is_large else 96
    meta=json.loads((ck.private(joined)/"settings.json").read_bytes())
    slug=f"join_{ORIGIN}.json" if is_large else f"mail_{ORIGIN}_standard.json"
    prior=json.loads((ck.private(joined)/slug).read_bytes())
    assert meta["device"]=="cuda" and not meta["os_input"] and not meta["usd"]
    net,d=assembly.load(meta["checkpoint"],"cuda")
    assert d["stamp"]==meta["stamp"] and meta["digest"]==fp(meta["checkpoint"])
    out=ck.private(a.name)
    out.mkdir(exist_ok=False)
    ck.record(out/"settings.json",dict(**{k:meta[k] for k in ("seed","checkpoint","digest","os_input","usd")},
          previous=joined,study=a.study,device="cuda",ticks=steps,origin=ORIGIN,at=now(),
          code=ck.source(),updates=0))
    before=time.perf_counter()
    saved,item,comparison=load_live(meta["previous"],ORIGIN,meta,"cuda")
    assert prior["sha256"]==saved["sha256"]
    rows=stories(ORIGIN,"describe")
    n=len(rows)
    assert n==8
    stage=desktop.Desktop(ORIGIN,n,"cuda") if is_large else None
    v=desktop.Visit(net,stage,n) if is_large else Visit(net,"cuda",n)
    fn=wide.candidate if is_large else candidate
    reader,at10,trace,screen,_=fn(net,v.pad,rows,ORIGIN,item["sim"])
    gap=ck.differences(dict(state=at10,events=trace),comparison)
    assert gap<=1.e-6 and torch.equal(trace[:,:,12:],comparison["events"][:,:,12:])
    live,_=reader.run(screen,at10,TOTAL-10)
    del reader
    entry=use_pane(world.quadruple(item["sim"]),live)
    board=world.quadruple(item["world"])
    if is_large:
        base=8
        hidden=desktop.verify(net,stage,board,entry)
        stage.slice(base)
        view=slice(base,base+8)
        b,s=desktop.take(board,view),desktop.take(entry,view)
        tray=None
    else:
        base=0
        b,s=board,entry
        tray=world.quadruple(mail_world.deck(ORIGIN+mail_world.OFFSET,n,"cuda","standard"))
        hidden=mail_ui.check(net,b,s,tray,dial_world.reset(tray))
    assert hidden==0.
    raw=Trace(net,stage,b,s,tray).measure(b,s,steps)
    proof=audit(raw,prior,base)
    records=readout(rows,prior,raw,base,a.study)
    ck.record(out/"observations.json",dict(study=a.study,origin=ORIGIN,previous=joined,
            hidden=hidden,replay=gap,proof=proof,seconds=time.perf_counter()-before,
            ticks=steps,rows=records))
    print(a.study,proof,flush=True)
    assert proof["valid"]


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--study",required=True,choices=tuple(SOURCE))
    with torch.serialization.safe_globals([Live,Return,Stitch,Focus,Timed,Loaded]):
        run(p.parse_args())
