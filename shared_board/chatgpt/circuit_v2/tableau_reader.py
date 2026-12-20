"""Build a private, offline, synchronized viewer of actual saved simulated trajectories.

There is no policy in the viewer. A record must match the original actions,
checksums and final screen result before it is allowed in this comparison.
"""
import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import struct
import sys
import zlib

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from keyway_world import atlas
from tableau_world import (groups,stamp,cast,prompt,animation,Response,VARIANTS,
                           OBJECTS,BLANK)
from tableau_run import mark
from tableau_scores import reenact

MODELS={"clock":"Circuit · first fit","free":"Circuit · new read","paired":"Circuit · paired names",
        "rotated":"Circuit · wrong names","tied":"Circuit · time clamped",
        "gru":"GRU · first fit","grupair":"GRU · paired names","grufree":"GRU · new read"}


def number(x):
    return struct.pack(">I",x)


def chunk(code,content):
    return number(len(content))+code+content+number(zlib.crc32(code+content))


def raster(x):
    assert x.shape==(450,800,3) and x.dtype==np.uint8
    desc=number(800)+number(450)+bytes((8,2,0,0,0))
    stream=np.empty((450,2401),np.uint8)
    stream[:,0]=0
    stream[:,1:]=x.reshape(450,-1)
    packet=(b"\x89PNG\r\n\x1a\n"+chunk(b"IHDR",desc)+
            chunk(b"IDAT",zlib.compress(stream.tobytes(),4))+chunk(b"IEND",b""))
    return base64.b64encode(packet).decode("ascii")


class Archive:
    def __init__(self):
        self.index={}
        self.frames=[]

    def put(self,pixels):
        key=mark(pixels.tobytes())
        if key not in self.index:
            self.index[key]=len(self.frames)
            self.frames.append(raster(pixels))
        return self.index[key]


def path(root,arm,i):
    f="gp4" if arm.startswith("gru") else "pd4"
    if arm in ("clock","tied","gru"):
        return root/("v2tableau"+f+("tied" if arm=="tied" else "clock")+str(i))
    return root/("v2tableaur"+f+"clock"+str(i)+dict(grupair="paired",grufree="free").get(arm,arm))/"old"


def scene(archive,bank,d,v):
    q=Response(bank,d,0)
    actions=sha256()
    film=[]
    for x in animation(bank,d,v,(q.x,q.y)):
        film.append(archive.put(x))
        actions.update(x.tobytes())
    return dict(film=film,record=actions.hexdigest(),people=[cast(d,v,k) for k in range(5)],trials={})


def trial(archive,bank,d,v,role,doc,tape):
    voice=doc["trials"][5*VARIANTS.index(v)+role]
    reenact(voice,tape,bank,d,v,role)
    w=Response(bank,d,role)
    trail=[]
    b=None
    checks={}
    event=[]
    missed=0
    blank=0
    for i in range(len(tape)+1):
        if w.changed:
            w.frame()
            b=archive.put(w.base)
        if w.edge or i in (0,len(tape)):
            checks[i]=mark(w.frame().tobytes())
        note=""
        if w.dropped!=missed:
            missed=w.dropped
            note="No echo"
            blank=i
        elif w.edge==1:
            note="Press"
        elif w.edge==-1:
            note="Sent" if w.done else ("Release" if w.typed else "Field selected")
        elif w.history and w.time==w.history[-1]:
            note="Echo"
        if note:
            event.append([i,note])
        trail.append([b,round(w.x),round(w.y),int(w.down),w.text])
        if i<len(tape):
            w.step(tape[i])
    assert w.text==w.send and w.done
    return dict(steps=trail,events=event,test=checks,drop=blank,passed=voice["passed"],
                sent=w.send,clean=voice["clean"],delivered=voice["delivered"],
                time=w.release,trace=voice["trace"],attempts=w.attempts)


def compile_data(root,i,models,selected):
    bank,glyph=atlas(root)
    archive=Archive()
    pages=[]
    for d in groups():
        if d["group"] not in selected:
            continue
        name=d["condition"]+str(d["group"])
        movie={v:scene(archive,bank,d,v) for v in VARIANTS}
        for arm in models:
            folder=path(root,arm,i)
            fit=folder.parent if folder.name=="old" else folder
            proof=json.loads((fit/"fit.json").read_bytes())
            assert proof["alphabet"]==glyph and proof["seed"]==i
            doc=json.loads((folder/(name+".json")).read_bytes())
            assert doc["scene"]==stamp(d) and doc["fit"]==proof["sha256"]
            f=folder/(name+".npz")
            assert mark(f.read_bytes())==doc["trace"]
            with np.load(f,allow_pickle=False) as tape:
                for idx,v in enumerate(VARIANTS):
                    stage=movie[v]
                    info=doc["takes"][idx]
                    assert stage["record"]==info["record"] and info["variant"]==v
                    assert mark(tape[v].tobytes())==info["action"] and not tape[v].any()
                    assert len(stage["film"])+BLANK==len(tape[v])
                    stage["trials"][arm]=[trial(archive,bank,d,v,k,doc,tape[v+str(k)]) for k in range(5)]
        asks=[prompt(d,k) for k in range(5)]
        pages.append(dict(scene=d["group"]+1,condition=d["condition"],movie=movie,asks=asks,
                       names=d["people"],objects=[OBJECTS[j] for j in d["shapes"]],
                       delay=d["delay"],drop=d["drop"]))
        print(name,len(archive.frames),flush=True)
    return dict(pages=pages,blank=BLANK,sprites=archive.frames,seed=i,
                versions={key:MODELS[key] for key in models})


def build(root,seed,arms,which,out):
    assert out.isidentifier() and out.isascii() and len(out)<=45
    assert len(set(arms))==len(arms) and all(k in MODELS for k in arms)
    assert len(arms)>0 and 0<=(min(which))<=max(which)<12
    package=compile_data(root,seed,arms,which)
    template=Path(__file__).with_name("tableau_reader.html").read_text(encoding="utf-8")
    assert template.count("/*PAYLOAD*/{}")==1
    data=json.dumps(package,separators=(",",":"),ensure_ascii=True).replace("<",r"\u003c")
    page=template.replace("/*PAYLOAD*/{}",data).encode("utf-8")
    store=root/"private_readings"
    store.mkdir(exist_ok=True)
    dst=store/(out+".html")
    if dst.exists():
        assert dst.read_bytes()==page
    else:
        with dst.open("xb") as stream:
            stream.write(page)
    print(out,seed,len(arms),len(package["pages"]),len(page),sha256(page).hexdigest())


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("name")
    cli.add_argument("models",nargs="+",choices=MODELS)
    cli.add_argument("--seed",type=int,choices=(1,2,3),default=1)
    cli.add_argument("--groups",nargs="+",type=int,default=[0,3,11])
    a=cli.parse_args()
    build(a.root,a.seed,a.models,a.groups,a.name)
