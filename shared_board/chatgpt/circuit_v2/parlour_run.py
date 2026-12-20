"""Replay direct visits and retest only the destination choice from screen pixels."""
from pathlib import Path
from hashlib import sha256
import argparse
import sys
import time
import json

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from parlour_cases import (verify,cases,RULES,STAGES,layout,subjects,BRANCH,ask)
from quarto_run import folder,setup,index,Menu,restore,FAMILIES,COURSES,LIMIT,save
from doorway_cell import THRESHOLD,line
from daybook_run import direct
from ribbon_port import initialize
from galley_run import codes,replay,state_distance
from book_train import digest,signature,store

PREVIOUS={"item":"draft","edit_prop":"edit_ack","idea_prop":"idea_ack",
           "edit_name":"edit_prop","idea_name":"idea_prop"}


def place(root,f,i,course):
    return root/("v2parlour"+course+f+str(i))


def setup_probe(path,reference,control):
    code={k:digest(Path(__file__).with_name(k+".py")) for k in (
            "parlour_run","parlour_cases","daybook_run","doorway_cell","quarto_run")}
    old={k:digest(path/("case"+str(k)+".json")) for k in range(4)}
    return dict(cases=verify(),heads=[reference,control],previous=old,source=code,
                threshold=THRESHOLD,order=list(RULES),stages=list(STAGES))


def old_case(path,cfg,d):
    f=path/("case"+str(d["i"])+".json")
    v=json.loads(f.read_bytes())
    assert v["setup"]==signature(cfg) and v["control"]==digest(f.with_suffix(".private"))
    text=json.loads(f.with_suffix(".private").read_bytes())
    return {r["stage"]:r for r in v["rows"]},text


def states(pair,old,texts,d,i):
    """No candidate answers. The earlier control is checked after sampling."""
    positions={}
    history={}
    steps=[]
    def follow(s,k,route):
        new,msg,out=direct(pair,replay(s),ask(d,k)["prompt"],LIMIT)
        assert old[k]["comparison"] and old[k]["control"]==out and msg==texts[k]
        steps.append(dict(stage=k,draws=out["draws"],submitted=out["submitted"],
                          message=out["text"],rng=sha256(new[1].numpy().tobytes()).hexdigest()))
        if out["clean"]:
            positions[k]=new
            history[k]=route+[k]
            return new
    s=follow((None,initialize(i)),"draft",[])
    if s:
        s=follow(s,"item",history["draft"])
    if s:
        for mode in BRANCH:
            k=mode+"_ack"
            u=follow(s,k,history["item"])
            if u:
                follow(u,mode+"_prop",history[k])
    return positions,history,steps


def frame(actor,bank,d,stage,prompt,cursor=None):
    scene=Menu(bank,layout(d,stage),prompt,"natural",cursor)
    image=scene.frame()
    heard=line(actor.w,image,68)
    assert heard is not None and np.array_equal(heard,codes(prompt))
    scene.case.update(phrase="changed",grade=-9)
    scene.wish="irrelevant"
    assert np.array_equal(image,scene.frame())
    return image


def take(actor,px,state):
    y=actor.birth()
    if state is not None:
        y=y._replace(language=state[0],rng=state[1])
    s=actor.take(px,actor.ready(y))
    assert s.choice>=0 and bool(torch.isfinite(s.levels).all())
    z=tuple(map(float,s.levels.tolist()))
    return s,dict(choice=s.choice,write=z[0],chat=z[1],quiet=z[2],peak=max(z),
                   strict=int(max(z)>=THRESHOLD))


def physical(path,old,d,stage,prior,history,actor,bank,baseline):
    """Align the exact physical starting image with the direct prefix when comparable."""
    prev=PREVIOUS[stage]
    if not all(old[k]["delivered"] for k in history[prev]):
        return dict(aligned=0)
    current=old[stage]
    assert current["attempted"]
    file=path/(index(d,prev)+".json")
    assert old[prev]["receipt"]==digest(file)
    row=json.loads(file.read_bytes())
    scene=frame(actor,bank,d,stage,ask(d,stage)["prompt"],(row["x"],row["y"]))
    assert sha256(scene.tobytes()).hexdigest()==current["image"]
    s,b=take(actor,scene,prior)
    assert b==baseline
    error=max(abs(b[k]-current[m]) for k,m in (("write","write"),("chat","reply"),("quiet","rest")))
    return dict(aligned=1,choice_match=int(s.choice==current["choice"]),drift=error,
                physical=current["choice"],bad=current["bad_press"],typed_wrong=current["typed_wrong"],
                correct_word=current["answer"],trace=current["trace"])


def options(stage,positions,history):
    prev=PREVIOUS[stage]
    if prev not in positions:
        return {}
    live=positions[prev]
    back=history[prev][:-1]
    a=dict(live=live,sham=replay(live),empty=None,
           omitted=positions[back[-1]] if back else None,input=live)
    if stage!="item":
        other=("idea" if stage.startswith("edit_") else "edit")+prev[4:]
        if other in positions:
            a["cross"]=positions[other]
    return a


def read(path,pair,actor,control,bank,cfg,d,i):
    prior,text=old_case(path,cfg,d)
    positions,history,steps=states(pair,prior,text,d,i)
    outputs=[]
    aligned=[]
    for stage in STAGES:
        modes=options(stage,positions,history)
        if not modes:
            continue
        for j,prompt,goal in cases(d,stage):
            image=frame(actor,bank,d,stage,prompt)
            seen=sha256(image.tobytes()).hexdigest()
            for name in RULES:
                if name not in modes:
                    continue
                z=control if name=="input" else actor
                result,record=take(z,image,modes[name])
                if name=="live":
                    ref=result
                    before=record
                    if j<0:
                        q=physical(path,prior,d,stage,modes[name],history,actor,bank,record)
                        aligned.append(dict(stage=stage,**q))
                if name=="sham":
                    assert record==before and state_distance(ref.page.language,result.page.language)==0.
                if name=="input":
                    assert state_distance(ref.page.language,result.page.language)==0.
                outputs.append(dict(stage=stage,instruction=j,goal=goal,arm=name,frame=seen,**record))
    return dict(messages=steps,controls=aligned,choices=outputs)


@torch.inference_mode()
def run(root,f,i,course):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    out=place(root,f,i,course)
    out.mkdir(exist_ok=True)
    path=folder(root,f,i,course,"live")
    pair,actor,bank,proof=restore(root,f,i,course,"live")
    cfg=setup(root,f,i,course,"live",proof)
    assert cfg==json.loads((path/"settings.json").read_bytes())
    _,control,_,proof2=restore(root,f,i,course,"input")
    ref=folder(root,f,i,course,"input")
    cfg2=setup(root,f,i,course,"input",proof2)
    if (ref/"settings.json").is_file():
        assert cfg2==json.loads((ref/"settings.json").read_bytes())
    assert signature(proof["settings"])==signature(proof2["settings"])
    plan=setup_probe(path,signature(cfg),signature(cfg2))
    save(out/"settings.json",plan)
    hashes=[]
    for d in subjects():
        k=d["i"]
        dest=out/("case"+str(k)+".json")
        if not dest.exists():
            start=time.monotonic()
            data=read(path,pair,actor,control,bank,cfg,d,i)
            store(dest,dict(case=k,settings=signature(plan),seconds=time.monotonic()-start,**data))
        part=json.loads(dest.read_bytes())
        assert part["case"]==k and part["settings"]==signature(plan)
        hashes.append(digest(dest))
        print(f,i,course,k,len(part["choices"]),round(part["seconds"],1),flush=True)
    save(out/"result.json",dict(cases=hashes,settings=signature(plan)))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("family",choices=FAMILIES)
    p.add_argument("seed",type=int,choices=(1,2,3))
    p.add_argument("course",choices=COURSES)
    a=p.parse_args()
    run(a.root,a.family,a.seed,a.course)
