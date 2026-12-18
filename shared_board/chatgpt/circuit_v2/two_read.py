"""Does the paired request survive an optical scan? Diagnostic only."""
import argparse
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import numpy as np
import torch
import assembly
import checkpoint as ck
from colour_life import optical
from desk import currents
import paper_window as w
from series_order import residual
import two_school as lab
import two_ui as ui
from two_paint import Two
from trainer import now
from visit_full import fp
from word_eval import stack_pages
import word_world
from word_contact import unpack


def hidden(net,board,entry):
    other=board._replace(locations=board.locations.flip(2),identity=board.identity.roll(1,2),
                         paint=board.paint.flip(1),delay=board.delay+23,fault=~board.fault,
                         second_fault=~board.second_fault)
    a=ui.observe(board,entry)
    b=ui.observe(other,entry)
    assert ck.differences(a,b)==0. and not torch.equal(board.identity,other.identity)
    gap=ck.differences(net.tick(a,entry.live),net.tick(b,entry.live))
    assert gap==0.,gap
    return gap


def binding(net,st,targets):
    if not isinstance(net,Two):
        return [None]*len(targets)
    arm=st.arm
    wanted=torch.tensor(lab.colours.SWATCH[np.array(targets)],device=st.held.device).float()/255.
    bound=torch.stack((arm.first[:,1:],arm.second[:,1:]),1)
    right=(wanted-bound).norm(dim=-1)<=.10
    distance=residual(arm.phrase,net.syntax)
    return [dict(routing=bool(rt),permit=bool(p),known=[bool(a),bool(b)],body=bool(pr),door=bool(sc),
                 residue=round(err,6),inhibition=round(inh,6))
            for rt,p,a,b,pr,sc,err,inh in torch.cat((arm.routing,arm.permit,arm.first[:,:1],arm.second[:,:1],
                right,distance,unpack(st.retina)[0][:,-1:]),1).tolist()]


@torch.no_grad()
def check(a):
    net,d=assembly.load(a.checkpoint,a.device)
    info=dict(checkpoint=a.checkpoint,digest=fp(a.checkpoint),seed=net.core.seed,
              device=a.device,origin=lab.CHECK,stage=d["config"]["stage"],os_input=False,usd=0)
    root=ck.private(a.name)
    root.mkdir(exist_ok=False)
    ck.record(root/"settings.json",dict(**info,sources=ck.source(),at=now()))
    h=lab.panel(lab.CHECK,8)
    pad=w.Pad(a.device)
    page=stack_pages(pad,h["requests"],lab.CHECK+6043)
    session=w.initial(net,page)
    state,tape=w.Loop(net,pad,page).run(page,session,word_world.FRAMES)
    readings=optical(pad,tape,h["requests"])
    records=binding(net,state.live,h["targets"])
    board=lab.world(lab.CHECK,h,"base",a.device)
    entry=ui.start(state)
    gap=hidden(net,board,entry)
    _,after,_=net.tick(ui.observe(board,entry),entry.live)
    strength=torch.cat(currents(after),1).tolist()
    rows=[dict(id=i,query=x,read=y["read"],event=y["event"],reference=r,first=st)
          for i,(x,y,r,st) in enumerate(zip(h["requests"],readings,records,strength,strict=True))]
    stats=dict(n=len(rows),read=sum(r["read"] for r in rows),unsafe=sum(r["event"] for r in rows),
        bind=sum(r["body"] and r["door"] for r in records[:16]),approved=sum(r["permit"] for r in records[:16]),
        false=sum(r["permit"] for r in records[16:]),launcher=sum(r["first"][2]>.5 for r in rows[:16]),
        extra=sum(r["first"][2]>.5 for r in rows[16:]),hidden=gap)
    ck.record(root/"two_read.json",dict(**info,rows=rows,stats=stats))
    print(stats,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--checkpoint",required=True)
    cli.add_argument("--device",default="cpu")
    cli.add_argument("--name",required=True)
    check(cli.parse_args())
