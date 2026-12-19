"""Read-only observer for an ATLAS pre-drawing failure, without desktop input."""
import argparse
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch

import assembly
import atlas_test as atlas
import checkpoint as ck
import dial
import dial_scene as ui
import dial_world as cards
import dock_choice as dock
import open_story as story
import paper_window as page
import postmark_test as post
from trainer import now
from word_contact import unpack


COLUMNS=("ready","visible","permit","fresh","available","view","free","allow",
         "cursor_x","cursor_y","lens_x","lens_y","tab","enter","idle","a","b","c","d","overlap",
         "live_tab","live_enter","simple_tab","simple_enter","alone_tab","alone_enter")


class Observer:
    """Watch the actual transmission. Extra measurements have no output to the learner."""
    def __init__(self,net,place):
        self.net=net
        self.place=place
        self.more=None

    def tick(self,obs,before):
        net=self.net
        y,live,p=net.tick(obs,before)
        light=net.patch(obs.pixels,live.lens[:,:6])
        optical=net.launch_sense(light)
        currents=dial.voltage(optical,net.dial)
        strip=light[:,:,dial.ROW:dial.ROW+dial.SIDE]
        simple=dial.voltage(dial.spatial(*dial.contacts(strip,net.filters)),net.dial)
        isolated=torch.full_like(light,.5)
        isolated[:,:,dial.ROW:dial.ROW+dial.SIDE]=strip
        alone=dial.voltage(net.launch_sense(isolated),net.dial)
        _,_,_,a,b=unpack(live.retina)
        gates=torch.cat((a,b,live.arm.permit,obs.fresh[:,None],1.-live.pause.pending,
                        live.lens[:,5:6],~(obs.keys>.5).any(1,keepdim=True)),1)
        allow=(gates>.5).all(1,keepdim=True)
        self.more=torch.cat((gates,allow,obs.cursor-self.place,live.lens[:,:2],
            y.keys[:,1+dial.TAB:2+dial.TAB],y.keys[:,1+dial.ENTER:2+dial.ENTER],
            y.keys[:,:1],optical[:,1:],currents[:,1:],
            simple[:,1:],alone[:,1:]),1)
        return y,live,p


class Survey(ui.Show):
    def step(self):
        observer=Observer(self.net,self.pad.stage.lights.place)
        after,z=ui.advance(observer,self.pad,self.deck,self.screen,self.state,self.drop)
        ui.copy(self.state,after)
        assert observer.more.shape[1]==len(COLUMNS)
        return torch.cat((z,observer.more),1)


def launch(net,origin,pool,cases,layouts,device):
    n=len(layouts)
    display=post.desktop.Desktop(origin,n,device)
    v=post.desktop.Visit(net,display,n)
    state=None
    for j in range(2):
        state,_=v.talk(post.prompt(cases,j),pool+1009*j,state)
    del v
    v=post.desktop.Visit(net,display,n)
    old=[r["before"] for r in layouts]
    favourite=[r["favourite"] for r in layouts]
    for j,msg in enumerate(story.hue_world.lesson(old,favourite)):
        state,_=v.talk(msg,origin+2003+1009*j,state)
    words=[r["request"] for r in layouts]
    screen=story.long.render(v.pad,words,origin+4001)
    deck=cards.make(origin+500608,n,device=device,plain=True)
    return v.pad,state,words,screen,deck


def describe(rows):
    out=[]
    for r in rows:
        active=[dict(zip(COLUMNS,x,strict=True)) for x in r["trace"]]
        unlocked=[z for z in active if z["allow"]]
        report={k:sum(z[k]>.5 for z in active) for k in COLUMNS[:8]}
        for k in ("live","simple","alone"):
            report[k]=sum(max(z[k+"_tab"],z[k+"_enter"])>=.65 for z in unlocked)
        report.update(id=r["id"],ticks=len(active),typed=sum(max(z["tab"],z["enter"])>=.65 for z in active))
        out.append(report)
    return out


def visit(net,study,device):
    origin,pool,cases,layouts=study
    pad,state,commands,screen,deck=launch(net,origin,pool,cases,layouts,device)
    step=len(pad.stage.lights.place)
    histories=[]
    visits=[]
    events=[]
    rows=[]
    for j in range(0,len(layouts),step):
        pad.stage.slice(j)
        def take(x):
            return ui.apply_tensors(lambda z:z[j:j+step],x)
        group,view=take(deck),take(screen)
        start=ui.initial(page.initial(net,view,take(state)),group)
        loop=Survey(net,pad,view,group,torch.zeros_like(group.start,dtype=torch.bool))
        end,tape,more=loop.visit(start)
        del loop
        extras=more[:,:,len(ui.EXTRA):].cpu().tolist()
        part=ui.events(tape,more[:,:,:len(ui.EXTRA)],end,group)
        for ev,raw in zip(part,extras,strict=True):
            ev["id"]+=j
            events.append(ev)
            rows.append(dict(id=ev["id"],trace=raw[:ev["ticks"]]))
        visits.append(end.owner)
        histories.append(tape)
    after=ui.apply_tensors(lambda *x:torch.cat(x),*visits)
    scans=dock.optical(pad,torch.cat(histories),commands)
    roles=dock.binding(net,after.live,[(r["a"],r["b"]) for r in layouts])
    drift=(dock.archive(state.live)!=dock.archive(after.live)).flatten(1).any(1)
    drift|=(state.live.charges.links!=after.live.charges.links).flatten(1).any(1)
    dock.judge(events,scans,roles,drift.tolist())
    return dict(origin=origin,image=dock.proof(cards.paint(deck,deck.start)),request=dock.proof(screen.frame),
                events=events,rows=rows,columns=COLUMNS,summary=describe(rows))


def matches(data,old):
    return all(data[k]==old[k] for k in ("origin","image","request","events"))


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    model,d=assembly.load(a.checkpoint,a.device)
    source=post.parent_check(a.checkpoint,"greet.json")
    seed=model.core.seed
    assert seed==source["seed"] and d["config"]["stage"]=="rehearse_greet"
    study=atlas.setup(a.panel)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    settings=dict(seed=seed,panel=a.panel,checkpoint=a.checkpoint,source=source["sha256"],
                  origin=study[0],updates=0,device=a.device,os_input=False,usd=0.)
    ck.record(folder/"settings.json",dict(**settings,at=now(),sources=ck.source()))
    previous=ck.private(f"v2atlasgreet{seed}p{a.panel:02d}cut")
    old=json.loads((previous/f"workspace_{study[0]}.json").read_bytes())
    t=time.perf_counter()
    result=visit(model,study,a.device)
    identical=matches(result,old)
    ck.record(folder/"trace.json",dict(settings=settings,**result,seconds=time.perf_counter()-t,
                                      identical=identical))
    print(seed,a.panel,identical,[x for x in result["summary"] if not x["typed"]])
    assert identical


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--panel",type=int,required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--device",default="cuda",choices=("cuda","cpu"))
    run(p.parse_args())
