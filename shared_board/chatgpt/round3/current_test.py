"""R3CURRENT. Exercise the actual controls and grade their recorded consequences."""
import argparse
from pathlib import Path
import random
import sys
import tempfile
import time
import tkinter as tk
import _tkinter
from unittest.mock import patch
from xml.etree import ElementTree as ET

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from current_lab import Lab,Journey,TAGS,strokes
from current_board import Board
from studio_scene import SVG
from canvas_cell import HOME
from canvas_exam import save,OUT
from way_report import read,write,paths,follow
from way_world import mark,WALK,VECTORS,ALPHA
from glyph_words import name

CODE="R3CURRENT"
SEEDS=(241769,973353)


def pump(ui,condition):
    then=time.monotonic()+60.
    while condition():
        if time.monotonic()>then:
            raise RuntimeError("The window did not finish")
        ui.root.tk.dooneevent(_tkinter.ALL_EVENTS|_tkinter.DONT_WAIT)
    ui.root.update_idletasks()


def submit(ui,text):
    ui.insert(text)
    ui.buttons["send"].invoke()
    pump(ui,lambda:ui.future is not None)
    assert ui.responded
    return ui.responded


def change(ui,key):
    ui.buttons[key].invoke()
    ui.root.update_idletasks()


def data(q):
    return dict(answer=q["answer"],cap=q["cap"],trace=q["trace"],active=q["active"],
                pointing=q["pointing"],writing=q["writing"],drawing=q["drawing"])


def verify_svg(ui,root):
    before=set(root.glob("*.svg"))
    change(ui,"export")
    saved=set(root.glob("*.svg"))-before
    if not saved:
        return False
    assert len(saved)==1
    doc=ET.parse(saved.pop()).getroot()
    assert doc.tag=="{"+SVG+"}svg"
    trips=[]
    for g in doc:
        assert g.tag=="{"+SVG+"}g" and len(g)==1
        t=[tuple(int(float(z)-.5) for z in v.split(",")) for v in g[0].get("points").split()]
        trips.append(t)
    return trips==strokes(ui.tip) and bool(trips)


def names(seed,page):
    r=random.Random(seed+551*page)
    used=set()
    return [name(r,used,True,r.randint(8,12)) for _ in range(2)]


def watch(ui,salt,page,root,example=False,motion="gate"):
    assert motion in ("gate","trade") and (not example or motion=="gate")
    ui.seed,ui.page=salt,page
    change(ui,"new")
    ui.speed.set(3)
    errors=[]
    ui.root.report_callback_exception=lambda typ,value,tb:errors.append(typ.__name__)
    check={}
    if example:
        change(ui,"demo")
        pump(ui,lambda:(ui.demo or ui.future or ui.timer or ui.playing) and not errors)
        sessions=list(ui.history)
        words=["dax","wug"]
    else:
        words=names(salt,page)
        sessions=[]
        for idx,word in zip((1,0),words,strict=True):
            ui.cards[idx].event_generate("<Button-1>",x=3,y=3)
            if ui.world.focus!=ui.world.slot[idx]:
                ui.select(ui.world.slot[idx])
            sessions.append(submit(ui,"This is a "+word+"."))
        sessions.append(submit(ui,"Point to "+words[0]+"."))
        if ui.playing:
            change(ui,"go")
        for _ in range(13):
            change(ui,"one")
        change(ui,"save")
        saved=ui.net.dump()
        bad=saved[:-1]+bytes([saved[-1]^1])
        try:
            ui.net.restore(bad)
            raise AssertionError("Accepted corrupt snapshot")
        except ValueError:
            assert ui.net.dump()==saved
        prefix="".join(ui.moves)
        change(ui,"new")
        change(ui,"load")
        check=dict(restored=ui.net.dump()==saved,prefix=prefix,corrupt_rejected=True)
        # Flip after the twentieth actual step. A hot field gets no reset.
        switched=False
        for _ in range(256-len(prefix)):
            if not ui.charged:
                break
            change(ui,"one")
            if len(ui.trace)==WALK+1 and not switched:
                change(ui,"flip" if motion=="gate" else "swap")
                switched=True
        change(ui,"black")
        sessions.append(submit(ui,"Draw "+words[0]+"."))
    assert not errors,errors
    tape=check.get("prefix","")+"".join(ui.moves)
    art=verify_svg(ui,root)
    extra={} if motion=="gate" else dict(motion=motion,traded=ui.world.keys.tolist())
    return dict(**extra,example=example,salt=salt,page=page,words=words,gate=ui.world.index,
                hidden=ui.world.black,path=tape,positions=ui.trace,turns=[data(q) for q in sessions],
                check=check,svg=art)


def packet(ui,all_sets=True):
    ui.testing=True
    root=HOME/CODE
    root.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as d:
        home=Path(d)
        with patch("memory_session.private_folder",lambda k:home),patch(
                "studio_scene.private_folder",lambda k:home):
            demo=watch(ui,SEEDS[0],ui.page,home,True)
            panels=[]
            if all_sets:
                for s in SEEDS:
                    for j in range(3):
                        panels.append(watch(ui,s,j,home))
                        print(ui.net.tag,s,j,flush=True)
    return dict(tag=ui.net.tag,models=ui.net.parts,demo=demo,tests=panels)


def grade(rec):
    seed,page=rec["salt"],rec["page"]
    w=Board(seed,page)
    word=rec["words"]
    first=int(not rec["example"])
    assert word==(names(seed,page) if first else ["dax","wug"])
    expected=[x.capitalize()+"." for x in [*word,word[0],word[0]]]
    active=rec["turns"]
    voice=len(active)==4 and all(not r["cap"] and r["answer"]==q
                       for q,r in zip(expected,active))
    ink=False
    if len(active)==4:
        trip=active[-1]["trace"]
        shown={48*y+x for x,y,j in trip if j is not None}
        p=np.flatnonzero(w.bits[first])
        goal=set(48*(16+p//16)+16+p%16)
        ink=(active[-1]["drawing"] and shown==goal and len(strokes(trip))==1 and
             not active[-1]["active"] and tuple(trip[0][:2])==tuple(rec["positions"][-1]))
    fields=[]
    law=rec.get("motion","gate")
    for j,scene in enumerate((w.original,w.other if law=="gate" else w.original)):
        if law=="trade" and j:
            w.trade()
            assert rec["traded"]==w.keys.tolist()
        m=mark(scene,w.keys,first)
        fields.append((m,paths(m)))
    route=False
    if rec["path"] and rec["positions"] and rec["gate"]==int(law=="gate"):
        v=dict(origin=[[24,24]],finish=[list(rec["positions"][-1])],path=[rec["path"]])
        route=bool(follow(v,0,fields,law)["shortest"])
        trail=[(24,24)]
        for c in rec["path"]:
            a=ALPHA.index(c)
            if a<4:
                x,y=trail[-1]
                u,t=VECTORS[a]
                trail.append((x+u,y+t))
        route &= trail==[tuple(pt) for pt in rec["positions"]]
    save_ok=not first or (rec["check"]["restored"] and rec["check"]["corrupt_rejected"]
                           and rec["check"]["prefix"]=="h"*13)
    result=dict(speech=voice,route=route,drawing=ink,hidden=rec["hidden"],
                svg=rec["svg"],saved=save_ok)
    result["passed"]=all(result.values())
    return {k:int(v) for k,v in result.items()}


def buttons(ui):
    rec=packet(ui,False)
    rec["result"]=grade(rec["demo"])
    return rec


def run(tag):
    root=tk.Tk()
    root.withdraw()
    ui=Lab(root,Journey(tag))
    try:
        doc=packet(ui)
        save(OUT/CODE/(tag+"_test.json"),doc)
    finally:
        ui.close()


def report():
    table=[]
    for tag in TAGS:
        doc=read(OUT/CODE/(tag+"_test.json"))
        assert doc["tag"]==tag and len(doc["tests"])==6
        assert [(k["salt"],k["page"]) for k in doc["tests"]]==[
                            (s,j) for s in SEEDS for j in range(3)]
        for e in (doc["demo"],*doc["tests"]):
            result=grade(e)
            table.append(dict(model=tag[0],seed=tag[1],salt=e["salt"],page=e["page"],
                            demo=int(e["example"]),**result))
        print(tag,sum(v["passed"] for v in table[-7:]),"of seven")
    write(OUT/CODE/"per_panel.csv",table)


if __name__=="__main__":
    torch.set_num_threads(1)
    cli=argparse.ArgumentParser()
    cli.add_argument("--jobs",nargs="+",choices=TAGS,default=())
    args=cli.parse_args()
    for k in args.jobs:
        run(k)
    if not args.jobs or set(args.jobs)==set(TAGS):
        report()
