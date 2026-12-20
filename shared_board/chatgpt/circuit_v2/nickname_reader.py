"""Render private split views of the two possible continuations of one live state."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from keyway_world import atlas
from tableau_world import BLANK,Response,animation,stamp
from tableau_reader import Archive
from nickname_scores import verify
from nickname_world import (Ask,STAGES,SHINE,legend,groups,truth,words)
from nickname_run import mark,tag,src


def frames(images,world,tape):
    result=[]
    b=None
    checks={}
    for i in range(len(tape)+1):
        if world.changed:
            world.frame()
            b=images.put(world.base)
        if world.edge or i in (0,len(tape)):
            checks[i]=mark(world.frame().tobytes())
        result.append([b,round(world.x),round(world.y),int(world.down),world.text,world.dropped])
        if i<len(tape):
            world.step(tape[i])
    return dict(track=result,checks=checks,release=world.release,actual=world.send)


def version(root,seed,family,k,d,images,glyphs):
    folder=root/("v2nickname"+tag(family,seed,k))
    a=d["label"]+str(d["group"])
    doc=json.loads((folder/(a+".json")).read_bytes())
    seal=json.loads((folder/"settings.json").read_bytes())
    assert seal["program"]==src() and doc["config"]==stamp(seal)
    f=folder/(a+".npz")
    verify(root,f,doc,glyphs,d)
    start=Response(glyphs,d,0)
    film=[images.put(x) for x in animation(glyphs,d,"original",(start.x,start.y))]
    parts={}
    for j,stage in enumerate(STAGES):
        replies=[]
        for r in doc["answers"][5*j:5*j+5]:
            query=r["role"]
            xy=(r["start_x"],r["start_y"])
            scene=Ask(glyphs,d,query,xy)
            if not replies:
                plate=images.put(legend(glyphs,d,stage,xy))
            with np.load(f,allow_pickle=False) as steps:
                p=frames(images,scene,steps[stage+str(query)])
            assert scene.send==scene.text and r["answer"]==mark(np.asarray(
                      [ord(q)-32 for q in p["actual"]],dtype=np.int16).tobytes())
            p.update(ok=r["passed"],question=words(d,query),expected=truth(d,stage,query),
                     retry=r["dropped"],intent=r["intent"],untouched=query==4,
                     delivered=r["delivered"],before=r["before"])
            replies.append(p)
        parts[stage]=dict(plate=plate,replies=replies,source=doc["cards"][j]["before"])
    assert parts["change"]["source"]==parts["sham"]["source"]
    return dict(film=film,**parts,passed=doc["passed"])


def build(root,out,family,i,cycles):
    assert out.isidentifier() and out.isascii() and len(out)<35
    glyphs,_=atlas(root)
    images=Archive()
    cases=[]
    for d in groups():
        if d["group"] not in (0,11):
            continue
        versions={str(k):version(root,i,family,k,d,images,glyphs) for k in cycles}
        assert len({v["sham"]["source"] for v in versions.values()})==1
        cases.append(dict(label=d["label"],kind=d["condition"],scene=d["group"]+1,
                          names=d["aliases"],branch=versions))
    script=Path(__file__).with_name("nickname_reader.html").read_text(encoding="utf8")
    css=Path(__file__).with_name("tableau_reader.html").read_text(encoding="utf8").split("<style>")[1].split("</style>")[0]
    packet=dict(cycles=cycles,family=family,seed=i,cases=cases,frames=images.frames,
                shine=SHINE,blank=BLANK)
    stream=json.dumps(packet,separators=(",",":"),ensure_ascii=True).replace("<",r"\u003c")
    html=script.replace("/*STYLES*/",css).replace("/*PRIVATE*/{}",stream).encode("utf8")
    folder=root/"private_readings"
    folder.mkdir(exist_ok=True)
    f=folder/(out+".html")
    if f.exists():
        assert f.read_bytes()==html
    else:
        with f.open("xb") as handle:
            handle.write(html)
    print(out,len(cases),len(images.frames),len(html),mark(html),flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("output")
    cli.add_argument("--form",choices=("PD4","GP4"),default="PD4")
    cli.add_argument("--seed",type=int,choices=(1,2,3),default=1)
    cli.add_argument("--cycles",nargs="+",choices=(1,4,16),type=int,default=[4])
    a=cli.parse_args()
    build(a.root,a.output,a.form,a.seed,a.cycles)
