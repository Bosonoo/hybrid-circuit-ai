"""R3DESIGN. Drive the widgets, replay what they actually did, verify the SVG."""
import argparse
from pathlib import Path
import sys
import tkinter as tk
import tempfile
from unittest.mock import patch
import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from design_lab import DesignLab,Companion,TAGS
from current_test import (names,Board,strokes,mark,paths,ALPHA,VECTORS,follow,WALK,
                          pump,submit,change,data,verify_svg,OUT,HOME,save,read,write)
from permit_report import verify

CODE="R3DESIGN"
SALTS=(164191,367663)


def inputs(seed,page,which,example):
    a,b=(["dax","wug"] if example else names(seed,page))
    new="daxil" if example else names(seed+1577,page)[1]
    assert len(set((a,b,new)))==3
    pick=(a,b)[which]
    now=(new,b)[which]
    study=["This is a "+a+".","This is a "+b+".","My badge uses "+b+".",
           "Your badge uses "+b+".","What is my badge?","Change my badge to "+pick+".",
           "Do not draw my badge.","What is your badge?","What is my badge?",
           "Call this "+new+" instead.","What is my badge?",
           "Point to my badge.","Draw my badge."]
    expected=[a,b,b,b,b,pick,None,b,pick,new,now,now,now]
    return study,[v.capitalize()+"." if v else None for v in expected]


def visit(ui,folder,seed,page,which,law,example=False):
    ui.seed,ui.page=seed,page
    change(ui,"new")
    ui.speed.set(3)
    notes=[]
    ui.root.report_callback_exception=lambda typ,value,tb:notes.append(typ.__name__)
    study=inputs(seed,page,which,example)[0]
    check={}
    if example:
        assert which==0 and law=="gate" and list(ui.example_messages)==study
        change(ui,"demo")
        pump(ui,lambda:(ui.demo or ui.future or ui.timer or ui.playing) and not notes)
        turns=list(ui.history)
    else:
        turns=[]
        for i,q in enumerate(study[:-1]):
            if i in (0,1,9):
                ui.select(ui.world.slot[int(i==1)])
            turns.append(submit(ui,q))
            if ui.playing:
                change(ui,"go")
            if i==9:
                # Read the renamed picture through storage from a fresh state.
                change(ui,"save")
                raw=ui.net.dump()
                change(ui,"new")
                change(ui,"load")
                check["read"]=raw==ui.net.dump()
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
        check.update(restored=ui.net.dump()==saved,prefix=prefix,corrupt_rejected=True)
        switched=False
        for _ in range(256-len(prefix)):
            if not ui.charged:
                break
            change(ui,"one")
            if len(ui.trace)==WALK+1 and not switched:
                change(ui,"flip" if law=="gate" else "swap")
                switched=True
        change(ui,"black")
        turns.append(submit(ui,study[-1]))
    assert not notes,notes
    return dict(salt=seed,page=page,which=which,motion=law,example=example,
                path=check.get("prefix","")+"".join(ui.moves),positions=ui.trace,
                turns=[data(q) for q in turns],check=check,gate=ui.world.index,
                hidden=ui.world.black,traded=ui.world.keys.tolist(),svg=verify_svg(ui,folder))


def grade(rec):
    seed,page=rec["salt"],rec["page"]
    w=Board(seed,page)
    first=rec["which"]
    _,expected=inputs(seed,page,first,rec["example"])
    active=rec["turns"]
    voice=len(active)==13 and all(not r["cap"] and (q is None or r["answer"]==q)
                                    for q,r in zip(expected,active))
    still=len(active)==13 and all(len(r["trace"])==1 and not r["active"] and not r["drawing"]
        and r["pointing"]==(i==11) and r["writing"]==(i in (0,1,9)) for i,r in enumerate(active[:-1]))
    # The first checker wrongly prohibited the requested point cue too.
    previous=len(active)==13 and all(len(r["trace"])==1 and not r["active"] and not r["drawing"]
        and not r["pointing"] and r["writing"]==(i in (0,1,9)) for i,r in enumerate(active[:-1]))
    ink=False
    if len(active)==13 and rec["positions"]:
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
    save_ok=rec["example"] or (rec["check"]["read"] and rec["check"]["restored"] and rec["check"]["corrupt_rejected"]
                           and rec["check"]["prefix"]=="h"*13)
    result=dict(speech=voice,still=still,route=route,drawing=ink,hidden=rec["hidden"],
                svg=rec["svg"],saved=save_ok)
    result["passed"]=all(result.values())
    result["previous_still"]=previous
    return {k:int(v) for k,v in result.items()}


def cases(ui,demo):
    ui.testing=True
    work=HOME/CODE
    work.mkdir(exist_ok=True,parents=True)
    with tempfile.TemporaryDirectory(dir=work) as d:
        folder=Path(d)
        with patch("memory_session.private_folder",lambda k:folder),patch(
                "studio_scene.private_folder",lambda k:folder):
            tests=[visit(ui,folder,ui.seed,ui.page,0,"gate",True)]
            if not demo:
                for i,salt in enumerate(SALTS):
                    for j in range(3):
                        for branch in range(2):
                            tests.append(visit(ui,folder,salt,j,branch,("gate","trade")[i]))
                            print(ui.net.tag,salt,j,branch,flush=True)
            return tests


def overview(ui):
    return grade(cases(ui,True)[0])


def run(tag):
    root=tk.Tk()
    root.withdraw()
    ui=DesignLab(root,Companion(tag))
    try:
        tests=cases(ui,False)
        save(OUT/CODE/(tag+"_test.json"),dict(tag=tag,models=ui.net.parts,tests=tests))
    finally:
        ui.close()


def report():
    table=[]
    for tag in TAGS:
        raw=read(OUT/CODE/(tag+"_test.json"))
        assert raw["models"]==verify(tag) and raw["tag"]==tag
        tests=raw["tests"]
        assert tests[0]["example"] and len(tests)==13
        assert [(t["salt"],t["page"],t["which"],t["motion"]) for t in tests[1:]]==[
            (s,j,k,("gate","trade")[i]) for i,s in enumerate(SALTS) for j in range(3) for k in (0,1)]
        for t in tests:
            table.append(dict(model=tag[0],seed=int(tag[1]),salt=t["salt"],page=t["page"],
                     style="demo" if t["example"] else t["motion"],which=t["which"],
                     ticks=len(t["path"]),**grade(t)))
        print(tag,sum(x["passed"] for x in table[-13:]),"of 13")
    write(OUT/CODE/"per_panel.csv",table)


if __name__=="__main__":
    torch.set_num_threads(1)
    args=argparse.ArgumentParser()
    args.add_argument("--jobs",nargs="+",default=(),choices=TAGS)
    todo=args.parse_args().jobs
    for tag in todo:
        run(tag)
    if not todo or set(todo)==set(TAGS):
        report()
