"""R3STUDIO. Exercise real local Tk buttons without displaying or saving the desktop."""
import argparse
import json
from pathlib import Path
import random
import sys
import tempfile
import time
import tkinter as tk
from unittest.mock import patch
from xml.etree import ElementTree as ET

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from studio_app import Window,Studio,DEMO,TAGS
from studio_scene import Screen,strokes,SVG
from glyph_words import name,digest
from glyph_cell import canvas
from canvas_cell import HOME,OUT
from canvas_exam import save
from glyph_report import write

CODE="R3STUDIO"
SETS=(314693,893449)


def tick(ui):
    end=time.monotonic()+60.
    while ui.busy():
        if time.monotonic()>end:
            raise RuntimeError("Display did not finish")
        ui.root.update()
    ui.root.update_idletasks()


def submit(ui,text):
    ui.insert(text)
    ui.buttons["send"].invoke()
    tick(ui)
    resp=ui.response
    assert resp is not None
    return dict(word=resp["answer"],cap=resp["cap"],active=resp["active"],
                trace=resp["trace"],mark=resp["marks"],teach=resp["writing"])


def enter(ui,cmd):
    ui.buttons[cmd].invoke()
    tick(ui)


def held(seed,page):
    r=random.Random(seed+431*page)
    if seed==SETS[0] and page==0:
        return "dax","wug"
    taken=set()
    return tuple(name(r,taken,True,r.randint(8,12)) for _ in range(2))


def plan(page):
    camera=Screen()
    camera.scene(page)
    src=camera.patches.clone()
    goal=torch.zeros_like(src)
    goal[3],goal[5]=src[2],src[4]
    pic=canvas(goal)
    return digest(pic),torch.nonzero(pic.flatten()).flatten().tolist()


def xml(path,expected):
    tree=ET.parse(path)
    root=tree.getroot()
    assert root.tag=="{"+SVG+"}svg"
    geometry=[]
    for group in root:
        assert group.tag=="{"+SVG+"}g" and len(group)==1
        p=group[0]
        values=p.get("points").split(" ")
        trace=[tuple(int(float(z)-.5) for z in value.split(",")) for value in values]
        geometry.append(trace)
    assert len(geometry)==len(expected)
    assert all(a==b or (len(b)==1 and a==b+b) for a,b in zip(geometry,expected,strict=True))
    if len(root)<2:
        return False
    neighbour=ET.tostring(root[1])
    shape=ET.tostring(root[0][0])
    root[0].set("stroke","#E07149")
    other=ET.fromstring(ET.tostring(root))
    return (other[0].get("stroke")=="#E07149" and ET.tostring(other[1])==neighbour and
            ET.tostring(other[0][0])==shape and other[1].get("stroke")=="#164e58")


def checks(ui,seed,page):
    enter(ui,"reset")
    for j in range(page):
        enter(ui,"next")
    a,b=held(seed,page)
    observed=[submit(ui,f"This is a {a}.")]
    ui.photo.focus=4
    ui.card()
    observed.append(submit(ui,f"This is a {b}."))
    ui.photo.focus=2
    ui.card()
    observed.append(submit(ui,"What is this?"))
    ui.photo.focus=None
    ui.card()
    observed.append(submit(ui,f"Point to {a}."))
    enter(ui,"hide")
    assert not ui.photo.photo().any()
    enter(ui,"save")
    state=ui.model.dump()
    damaged=state[:-1]+bytes([state[-1]^1])
    try:
        ui.model.restore(damaged)
        raise AssertionError("Damaged state accepted")
    except ValueError:
        assert state==ui.model.dump()
    message=f"Put {a} left of {b}."
    observed.append(submit(ui,message))
    group=strokes(ui.paper)
    ok=False
    if group:
        enter(ui,"export")
        ok=xml(ui.saved_art,group)
        enter(ui,"replay")
    enter(ui,"reset")
    enter(ui,"load")
    assert not ui.photo.photo().any()
    same=state==ui.model.dump()
    observed.append(submit(ui,message))
    assert len(observed)==6
    return dict(seed=seed,page=page,lessons=[a,b],proof=plan(page)[0],turns=observed,
                state=same,independent=ok)


def suite(ui):
    ui.testing=True
    name=ui.model.tag
    root=HOME/CODE
    root.mkdir(parents=True,exist_ok=True)
    # No read or write to personal saves. All files made here disappear.
    with tempfile.TemporaryDirectory(dir=root) as private:
        def local(key):
            return Path(private)
        with patch("memory_session.private_folder",local),patch("studio_scene.private_folder",local):
            for k in ("local","brief","normal"):
                enter(ui,"steps")
                assert ui.model.model.settle==k
            enter(ui,"edit")
            ui.photo.edit(0,[(2,2),(2,9),(10,9)])
            assert ui.photo.patches[0].sum()==16
            enter(ui,"next")
            assert not ui.photo.patches[0].any()
            enter(ui,"edit")
            enter(ui,"demo")
            example=dict(answer=ui.response["answer"],trace=ui.response["trace"])
            data=[checks(ui,s,j) for s in SETS for j in range(3)]
    return dict(tag=name,identity=ui.model.parts,example=example,visits=data)


def grade(doc):
    table=[]
    for entry,(s,j) in zip(doc["visits"],((s,j) for s in SETS for j in range(3)),strict=True):
        a,b=held(s,j)
        assert list((a,b))==entry["lessons"] and (entry["seed"],entry["page"])==(s,j)
        stamp,target=plan(j)
        assert stamp==entry["proof"]
        seq=entry["turns"]
        assert len(seq)==6
        say=lambda k,n:seq[k]["word"]==n.capitalize()+"." and not seq[k]["cap"]
        still=lambda k:len(seq[k]["trace"])==1 and not seq[k]["active"]
        def made(k):
            q=seq[k]
            p=strokes(q["trace"])
            ink=sorted({x+48*y for g in p for x,y in g})
            return (ink==target and len(p)==2 and not q["active"] and q["trace"][-1][2] is None)
        intro=say(0,a) and say(1,b) and all(still(i) and seq[i]["teach"] for i in (0,1))
        ask=say(2,a) and still(2)
        move=seq[3]["trace"]
        point=(say(3,a) and list(move[-1][:2])==[40,8] and not strokes(move) and not seq[3]["active"])
        draw=say(4,a) and made(4)
        restore=entry["state"] and seq[4]==seq[5]
        again=say(5,a) and made(5)
        independent=entry["independent"]
        exact=all((intro,ask,point,draw,restore,again,independent))
        table.append(dict(teach=int(intro),identify=int(ask),reach=int(point),draw=int(draw),
            resume=int(restore),again=int(again),editable=int(independent),joint=int(exact)))
    return {k:sum(v[k] for v in table) for k in table[0]}


def controls(ui):
    record=suite(ui)
    print(ui.model.tag,grade(record))


def run(tag,make=Studio,code=CODE):
    model=make(tag)
    root=tk.Tk()
    root.withdraw()
    ui=Window(root,model)
    try:
        result=suite(ui)
    finally:
        ui.close()
    save(OUT/code/(tag+"_test.json"),result)
    doc=json.loads((OUT/code/(tag+"_test.json")).read_text())
    print(tag,grade(doc),flush=True)


def report(code=CODE,reference="R3CANVAS"):
    rows=[]
    for tag in TAGS:
        path=tag+"_test.json"
        doc=json.loads((OUT/code/path).read_text())
        control=json.loads((OUT/reference/path).read_text())
        assert doc["identity"]==control["models"] and doc["tag"]==tag
        counts=grade(doc)
        row=dict(model=tag[0],seed=int(tag[-1]),n=6,**counts,passed=int(counts["joint"]==6))
        rows.append(row)
        print(row)
    write(OUT/code/"per_panel.csv",rows)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--jobs",nargs="+",choices=TAGS,default=[])
    cli.add_argument("--report",action="store_true")
    args=cli.parse_args()
    torch.set_num_threads(1)
    for tag in args.jobs:
        run(tag)
    if args.report:
        report()
