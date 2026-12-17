"""R3VERB. Exercise the real local studio buttons, numerical saves and SVG."""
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
from verb_lab import VerbLab,Companion,TAGS,WAIT,PREVIEW,COMMIT,WATCH
from current_test import (names,Board,strokes,mark,paths,ALPHA,VECTORS,follow,WALK,
                          pump,submit,change,data,verify_svg,OUT,HOME,save,read,write)
from consent_report import verify
from mep_world import lexicon

CODE="R3VERB"
SALTS=(380269,534079)


def inputs(seed,page,which,example):
    a,b=(["dax","wug"] if example else names(seed,page))
    new="daxil" if example else names(seed+1577,page)[1]
    assert len(set((a,b,new)))==3
    vocab=lexicon(True)
    ix=0 if example else (seed+page*47)%len(vocab)
    v,rival=vocab[ix],vocab[(ix+len(vocab)//2)%len(vocab)]
    plan=VerbLab.example_messages
    study=[q.replace("daxil",new).replace("dax",a).replace("wug",b)
          .replace("mep",v).replace("nep",rival) for q in plan]
    # The B convention depends on the board, independently of the A lesson.
    other=int(example or (seed+page)%2==0)
    drills={5:(v,which==0),6:(rival,False),11:(v,other==0),12:(rival,True)}
    now=(new,b)[which]
    pick=(a,b)[which]
    alt=(a,b)[other]
    expected=[a,b,b,b,b,None,None,None,b,a,pick,None,None,a,alt,a,pick,alt,new,now,now,now]
    return study,[v.capitalize()+"." if v else None for v in expected],drills


def visit(ui,folder,seed,page,which,law,example=False):
    ui.seed,ui.page=seed,page
    change(ui,"new")
    ui.speed.set(3)
    notes=[]
    ui.root.report_callback_exception=lambda typ,value,tb:notes.append(typ.__name__)
    study,_,drills=inputs(seed,page,which,example)
    check={}
    if example:
        assert which==0 and law=="gate" and list(ui.example_messages)==study
        change(ui,"demo")
        pump(ui,lambda:(ui.demo or ui.future or ui.timer or ui.playing) and not notes)
        turns=list(ui.history)
    else:
        turns=[]
        for i,q in enumerate(study[:-1]):
            if i in (5,11,15):
                change(ui,"toolB" if i==11 else "toolA")
            if i in (0,1,7,9,13,15,18):
                ui.select(ui.world.slot[int(i==1)])
            if i in drills:
                v,keep=drills[i]
                ui.word.set(v)
                change(ui,"commit" if keep else "preview")
                pump(ui,lambda:ui.future is not None and not notes)
                assert not notes
                turns.append(ui.responded)
                ui.word.set("unused")
            else:
                turns.append(submit(ui,q))
            if ui.playing:
                change(ui,"go")
            if i in (6,18):
                change(ui,"save")
                raw=ui.net.dump()
                change(ui,"new")
                change(ui,"load")
                check["word" if i==6 else "read"]=raw==ui.net.dump()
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
                turns=[dict(**data(q),event=q["event"],changed=q["changed"]) for q in turns],check=check,gate=ui.world.index,
                hidden=ui.world.black,traded=ui.world.keys.tolist(),svg=verify_svg(ui,folder))


def grade(rec):
    seed,page=rec["salt"],rec["page"]
    w=Board(seed,page)
    first=rec["which"]
    _,expected,drills=inputs(seed,page,first,rec["example"])
    active=rec["turns"]
    voice=len(active)==22 and all(not r["cap"] and (q is None or r["answer"]==q)
                                    for q,r in zip(expected,active))
    still=len(active)==22 and all(len(r["trace"])==1 and not r["active"] and not r["drawing"]
        and r["pointing"]==(i==20) and r["writing"]==(i in (0,1,18)) for i,r in enumerate(active[:-1]))
    admitted=len(active)==22 and all(active[k]["event"]==WATCH and not active[k]["changed"] for k in drills)
    held=len(active)==22 and active[7]["event"]==WAIT and not active[7]["changed"]
    decisions={9:drills[5][1],13:drills[11][1],15:drills[5][1]}
    applied=len(active)==22 and all(active[i]["event"]==(COMMIT if keep else PREVIEW) and
                        active[i]["changed"]==keep for i,keep in decisions.items())
    ink=right_of_goal=False
    if len(active)==len(expected) and rec["positions"]:
        trip=active[-1]["trace"]
        shown={48*y+x for x,y,j in trip if j is not None}
        p=np.flatnonzero(w.bits[first])
        goal=set(48*(16+p//16)+16+p%16)
        right_of_goal=shown=={v+16 for v in goal}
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
    save_ok=rec["example"] or (rec["check"]["read"] and rec["check"]["word"] and rec["check"]["restored"] and rec["check"]["corrupt_rejected"]
                           and rec["check"]["prefix"]=="h"*13)
    result=dict(speech=voice,still=still,route=route,drawing=ink,hidden=rec["hidden"],
                svg=rec["svg"],saved=save_ok,watched=admitted,held=held,edits=applied)
    result["passed"]=all(result.values())
    result["right_by_16"]=bool(right_of_goal)
    # The first checker used the 13-turn Design Lab length for a 22-turn tour.
    result["initial_ink_gate"]=len(active)==13 and len(active)==len(expected) and ink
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
    ui=VerbLab(root,Companion(tag))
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
