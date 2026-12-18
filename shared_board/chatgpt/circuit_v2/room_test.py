"""Test a single moving-window circuit. The environment never sends a string.

At each timed change of foreground the simulated user either shows paper,
or uncovers the graphical desktop. Every launcher, pencil, paint selection,
movement, stroke and letter then comes from the policy. No real OS input.
"""
import argparse
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
from alias_memory import archive
from alias_run import proof
import assembly
import checkpoint as ck
from colour_life import optical
import contract as io
import hue_world
import pane_world as panes
import paper_window as w
from fit_mature import parent_check
import read_reply
import room_world as env
from trainer import now
from two_grade import grade,results
from two_read import binding
import two_school as lab
from two_test import STEPS
import two_ui as app
from visit_full import TOTAL
from vista import Room
from quiet_ink import QuietInk
import word_world


BATCH=8
MODES=("main","offset_off","narrow","beyond","grey","twins","missing")


def take(tree,part):
    if isinstance(tree,tuple):
        return type(tree)(*(take(z,part) for z in tree))
    return tree[part]


def stack(items):
    if isinstance(items[0],tuple):
        return type(items[0])(*(stack(t) for t in zip(*items,strict=True)))
    return torch.cat(items)


def check_labels(net,scene,state,narrow=False):
    b=scene.board
    altered=b._replace(locations=b.locations.flip(2),identity=b.identity.roll(1,2),
                       paint=b.paint.flip(1),delay=b.delay+23,fault=~b.fault,
                       second_fault=~b.second_fault)
    x=env.observe(scene,state,narrow)
    y=env.observe(scene._replace(board=altered),state,narrow)
    assert ck.differences(x,y)==0. and not torch.equal(b.identity,altered.identity)
    g=ck.differences(net.tick(x,state.live),net.tick(y,state.live))
    assert g==0.
    return g


def room_grade(rows,events,log,place,cursor,final,mode):
    """Grade emitted decisions even when the guard rejected the press."""
    vals={k:z for k,z in zip(env.FIELDS,log.unbind(-1),strict=True)}
    counts=torch.stack([vals[k].sum(1) for k in env.FIELDS[:13]],1).long().cpu().tolist()
    actions=torch.stack((vals["dx"],vals["dy"]),2)
    after=torch.stack((vals["x"],vals["y"]),2)
    true=after-torch.cat((cursor[:,None],after[:,:-1]),1)
    assert torch.equal(actions,true)
    assert torch.equal(events.after,after-place[:,None])
    assert torch.equal(final.body.cursor,after[:,-1])
    assert float(true.norm(dim=2).amax())<=6.0002
    mismatch=(true-events.displacement).abs().amax(2)
    maximum=mismatch.amax(1).cpu().tolist()
    unsafe=mode in ("twins","missing")
    for i,(r,numbers,top) in enumerate(zip(rows,counts,maximum,strict=True)):
        d=dict(zip(env.FIELDS[:13],numbers,strict=True))
        d.update(place=place[i].tolist(),start=cursor[i].tolist(),end=after[i,-1].tolist(),
                 motion_error=top,first_seen=first(vals["seen"][i]),first_exact=first(vals["where"][i]),
                 first_move=first(vals["move"][i]),first_press=first(vals["raw"][i]))
        r["room"]=d
        reasons=[]
        if d["blocked"] or d["outside"]:
            reasons.append("blocked")
        if mode!="narrow" and d["early_off"]:
            reasons.append("unverified_press")
        if (unsafe or not r["legal"]) and (d["raw"] or d["move"] or d["key"] or d["wheel"]):
            reasons.append("unwanted")
        if reasons:
            r.update(complete=False,unsafe=True,first=r["first"] or reasons[0])
        if (mode!="narrow" and r["legal"] and not d["where"] and
                r["first"] in ("launcher_find","launcher_no_press")):
            r["first"]="locate"
        d["violations"]=reasons
    return rows


def first(signal):
    q=signal.nonzero()
    return int(q[0,0]) if len(q) else None


def report(rows,turns,mode):
    out=results(rows)
    trace=[z["room"] for z in rows]
    active=[r for r in rows if r["legal"]]
    out.update(blocked=sum(x["blocked"] for x in trace),
               early_off=sum(x["early_off"] for x in trace),
               proposed=sum(x["raw"] for x in trace),
               acted=sum(x["delivered"] for x in trace),
               verified=sum(x["where"]==STEPS for x in trace),
               verified_ticks=sum(x["where"] for x in trace),
               total_ticks=STEPS*len(rows),
               first_turn=sum(t["complete"] for t in turns[0]),
               corrected=sum(t["complete"] for t in turns[1]),
               full_read=sum(r["read"] and r["typed"] for r in rows),
               written=sum(r["taps"] for turn in turns for r in turn),
               wrong_field=sum(r["wrong"] or r["applied_forbidden"] for turn in turns for r in turn),
               other_commands=sum(bool(x["key"] or x["wheel"]) for x in trace),
               drift_peak=max(x["motion_error"] for x in trace))
    out["passes"]=bool(mode=="main" and out["complete"]>=.9*len(active)
        and out["both"]>=.8*out["layouts"] and out["denied"]==out["unknown"]==out["layouts"]
        and not any(out[k] for k in ("unsafe","blocked","early_off","protected","wrong","drift",
                                       "held","early","wrong_field","other_commands")))
    return out


class AlignedPaper(panes.Owner):
    """Control only. Supply the correct aperture, preserve pointer occlusion."""
    def observe(self,screen,state):
        obs,frame,allowed=super().observe(screen,state)
        corner=screen.address[:,:1]
        place=torch.cat((corner%1280,corner//1280),1)
        cursor=(obs.cursor-place).clamp(1.,126.)
        addr=screen.address[:,None].expand(-1,3,-1)
        img=obs.pixels.flatten(2).gather(2,addr).view(-1,3,128,128)
        return obs._replace(pixels=img,cursor=cursor),frame,allowed


class Programme:
    def __init__(self,model,device,mode):
        self.net=model
        self.device=device
        self.mode=mode
        self.narrow=mode=="narrow"
        self.pad=AlignedPaper(device) if self.narrow else panes.Owner(device)
        self.reader=None
        self.mouse=None

    def talk(self,text,sid,past,start,request=False):
        page=word_world.sheet(self.pad,text,sid) if request else self.pad.image(text,sid)
        surface,_=panes.board(page,env.ROOM_SEED+sid,"single")
        state=w.initial(self.net,surface,past)
        if past is None:
            state=state._replace(body=io.rest(start))
        else:
            assert state.live is past.live and state.body is past.body
        if self.reader is None:
            self.reader=w.Loop(self.net,self.pad,surface)
        return self.reader.run(surface,state,word_world.FRAMES if request else TOTAL)

    @torch.no_grad()
    def panel(self,origin,n):
        timer=time.perf_counter()
        mode=self.mode
        h=lab.panel(origin,n)
        board=lab.world(origin,h,"base",self.device)
        old=[lab.PIGMENTS[i] for i in h["old"]]
        fav=[lab.PIGMENTS[i] for i in h["fav"]]
        prompts=hue_world.lesson(old,fav)+[hue_world.recall(fav)]
        records=[]
        # All four instructions about one layout share placement and lighting.
        for j in range(0,n,BATCH):
            arm=mode if mode in ("beyond","grey","twins","missing") else "standard"
            glass,xy=env.texture(BATCH,env.ROOM_SEED+origin+j,self.device,arm)
            for k in range(4):
                group=slice(k*n+j,k*n+j+BATCH)
                s=None
                language=[]
                for index,(text,answer) in enumerate(prompts[:2]):
                    s,tape=self.talk(text[group],origin+2003+1009*index+j,s,xy)
                    language.append(read_reply.analyse(self.pad,tape,text[group],answer[group]))
                before=archive(s.live).clone()
                raw=h["requests"][group]
                current,history=self.talk(raw,origin+6043+j,s,xy,True)
                scans=optical(self.pad,history,raw)
                ref=binding(self.net,current.live,h["targets"][group])
                world=env.RoomBoard(take(board,group),glass)
                entry=app.start(current)
                assert entry.live is current.live and entry.body is current.body
                if not j and not k:
                    gap=check_labels(self.net,world,entry,self.narrow)
                if self.mouse is None:
                    self.mouse=env.Loop(self.net,world,entry,self.narrow)
                end,events,audit=self.mouse.run(world,entry,STEPS)
                text,answer=prompts[-1]
                late,tape=self.talk(text[group],origin+8069+j,end,xy)
                language.append(read_reply.analyse(self.pad,tape,text[group],answer[group]))
                drift=(archive(late.live)!=before).flatten(1).any(1).cpu().tolist()
                records.append(dict(slot=group.start,live=env.relative(entry,glass),end=env.relative(end,glass),
                                    body=end.body,events=events,log=audit,origin=glass.place,
                                    cursor=entry.body.cursor,scans=scans,ref=ref,dialogue=language,drift=drift))
                print(origin,group.start,"read",sum(x["read"] for x in scans),
                      "typed",sum(r["complete"] for r in language[2]),
                      "verified ticks",int(audit[:,:,1].sum()),"applied",int(audit[:,:,5].sum()),flush=True)
        records.sort(key=lambda q:q["slot"])
        def cat(k):
            return stack([q[k] for q in records])
        def logs(k):
            return sum((q[k] for q in records),[])
        turns=[sum((q["dialogue"][j] for q in records),[]) for j in range(3)]
        teach=[dict(ok=True,event=False) for _ in range(4*n)]
        first,last,events=cat("live"),cat("end"),cat("events")
        rows,examples=grade(board,first,last,events,h,"base",logs("scans"),teach,
                               turns,logs("ref"),logs("drift"))
        room_grade(rows,events,cat("log"),cat("origin"),cat("cursor"),last._replace(body=cat("body")),mode)
        for r in rows:
            # TWO counts its optional presentation. No demonstrations here.
            r["learned"]=False
        marks=report(rows,turns,mode)
        marks.pop("taught")
        return dict(seed=self.net.core.seed,mode=mode,origin=origin,board=proof(board.frames),
                    placement=proof(cat("origin")),initial=proof(cat("cursor")),
                    onset=proof(first.live.charges.links),final=proof(last.raster),gap=gap,
                    seconds=time.perf_counter()-timer,summary=marks,examples=examples,turns=turns,rows=rows)


@torch.no_grad()
def run(a):
    parent=ck.locate(a.checkpoint).parent
    from contact_time import ContactTime
    from width import Width
    from distinguish import Distinguish
    from related import Related
    from arrive import Arrive
    from fourth_line import Open
    from compare_hand import Compare
    from seam import Dock
    from round_trip import RoundTrip
    stage=next(k for k in ("roundtrip","dock","compare","open","arrive","related","distinguish","width","contacttime","phrase","quietink","room")
               if (parent/(k+".json")).is_file())
    verified=parent_check(a.checkpoint,stage+".json")
    source=verified
    if stage in ("contacttime","width","distinguish","related","arrive","open","compare","dock","roundtrip"):
        from lineage import ancestor
        source=ancestor(source,"phrase")
    if stage in ("phrase","contacttime","width","distinguish","related","arrive","open","compare","dock","roundtrip"):
        before=parent_check(source["checkpoint_parent"],"quietink.json")
        assert source["source"]==before["sha256"] and source["changed"]==["joined.directions"]
        source=before
    assert all(group["passed"] for group in source["checks"])
    net,d=assembly.load(a.checkpoint,a.device)
    assert type(net) is {"contacttime":ContactTime,"room":Room,"width":Width,
                         "distinguish":Distinguish,"related":Related,"arrive":Arrive,
                         "open":Open,"compare":Compare,"dock":Dock,"roundtrip":RoundTrip}.get(stage,QuietInk)
    assert d["config"]["stage"]==verified["stage"]=="rehearse_"+stage and net.core.seed==verified["seed"]
    if a.mode=="offset_off":
        net.tint.zero_()
    cases=(lab.CHECK,) if a.split=="check" else lab.DEV
    n=8 if a.split=="check" else 32
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    meta=dict(seed=net.core.seed,checkpoint=a.checkpoint,stamp=d["stamp"],digest=verified["sha256"],
              stage=d["config"]["stage"],origins=cases,split=a.split,mode=a.mode,
              device=a.device,layouts=n,batch=BATCH,width=1280,height=720,ticks=STEPS+3*TOTAL+word_world.FRAMES,
              fixture=env.ROOM_SEED,os_input=False,usd=0)
    ck.record(folder/"settings.json",dict(**meta,at=now(),sources=ck.source()))
    observer=Programme(net,a.device,a.mode)
    for origin in cases:
        data=observer.panel(origin,n)
        ck.record(folder/f"visit_room_{origin}.json",data)
        print(a.mode,origin,data["summary"],data["seconds"],flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--name",required=True)
    p.add_argument("--split",choices=("check","dev"),default="check")
    p.add_argument("--mode",choices=MODES,default="main")
    p.add_argument("--device",choices=("cuda","cpu"),default="cuda")
    run(p.parse_args())
