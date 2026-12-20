"""Reconstruct saved JOT trajectories privately. It never executes a model or drives a real input."""
from pathlib import Path
import argparse
import base64
import json
import re
import sys
import zlib

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from keyway_world import atlas,BLUE,RED
from jot_cases import layout,visits,stamp,ALIASES
from jot_scores import branch,verify,score
from jot_world import Notebook
from jot_trial import request,identity,digest


def pack(blob):
    return base64.b64encode(zlib.compress(blob,6)).decode("ascii")


class Tiles:
    """Share identical 50 x 50 RGB blocks. Render the 9 x 9 pointer last."""
    def __init__(self):
        self.lookup={}
        self.tiles=[]
        self.pages=[]
        self.keys={}

    def add(self,tile):
        if tile not in self.lookup:
            self.lookup[tile]=len(self.tiles)
            self.tiles.append(tile)
        return self.lookup[tile]

    def page(self,w):
        base=w.frame()
        assert base.shape==(450,800,3) and base.dtype==np.uint8
        raw=w.base.reshape(9,50,16,50,3).transpose(0,2,1,3,4).reshape(144,7500)
        entry=np.array([self.add(t.tobytes()) for t in raw],dtype="<u2").tobytes()
        if entry not in self.keys:
            self.keys[entry]=len(self.pages)
            self.pages.append(entry)
        return self.keys[entry]

    def payload(self):
        assert max(len(self.tiles),len(self.pages))<65536
        return dict(tiles=pack(b"".join(self.tiles)),pages=pack(b"".join(self.pages)),up=BLUE,down=RED)


def collection(root,model,trained,chosen,books,bank,fp):
    sub=root/("v2jot"+("trained" if trained else "before")+model)
    records=json.loads((sub/"desk.json").read_bytes())
    cfg=json.loads((sub/"settings.json").read_bytes())
    assert cfg["test"]==stamp() and cfg["run"]==model and cfg["after"]==trained and cfg["bank"]==fp
    assert digest((sub/"settings.json").read_bytes())==records["settings"]
    tests=verify(sub,records,bank)
    summary=score(records["rows"],tests)
    details=json.loads((sub/"replies.private").read_bytes())
    rows={identity(x["index"],x["stage"],x["changed"],x["view"]):x for x in records["rows"]}
    visits_data=[]
    with np.load(sub/"traces.npz",allow_pickle=False) as trace:
        def take(parent,stage,b=0,view="own"):
            w=branch(parent)
            tag=identity(i,stage,b,view)
            row=rows[tag]
            before,after,events,saved,sent,_,_,_,_,direct,heard=details[tag]
            prompt,note,answer,route=request(r,stage,b,view)
            tape=trace[tag]
            assert digest(tape.tobytes())==row["trace"]
            if view=="other":
                other=details[identity(i^1,"change",b,"own")][1]
                assert before==other
                w.note=other
            assert w.note==before
            w.cover=view=="hidden"
            w.changed=True
            track=np.empty((len(tape)+1,4),dtype="<u2")
            breaks=[]
            checks={}
            if row["active"]:
                w.request(prompt)
                assert digest(w.frame().tobytes())==row["first"]
                page=books.page(w)
                cursor=w.dropped
                prefix=w.time
                for t in range(len(track)):
                    if w.changed:
                        page=books.page(w)
                    x,y=round(w.x),round(w.y)
                    flags=bool(w.down)+2*bool(w.page)+4*bool(w.focus)+8*bool(w.pending)+16*bool(w.done)
                    track[t]=page,x,y,flags
                    if t in (0,len(tape)//2,len(tape)) or (w.events and w.events[-1][0]==prefix+t):
                        checks[t]=digest(w.frame().tobytes())
                    if t==len(tape):
                        break
                    w.step(tape[t])
                    if w.dropped>cursor:
                        cursor=w.dropped
                        breaks.append([t+1,"drop"])
                assert w.note==after and w.send==sent and w.stroke==saved and w.time==prefix+len(tape)
                breaks=sorted(breaks+[[k-prefix,label] for k,label in w.events])
                assert [z for _,z in breaks if z!="drop"]==events
                encoded=pack(track.tobytes())
            else:
                assert not len(tape)
                encoded=None
            record=dict(stage=stage,prompt=prompt,goal=answer,record=note,before=before,after=after,
                        events=events,actual=sent,direct=direct,observer=heard,route=route,marks=breaks,
                        frames=encoded,checks=checks,n=len(tape),complete=row["success"],
                        first=row["first_failure"],active=row["active"],unsafe=row["unsafe"],
                        pressed=row["attempts"],seen=row["seen"],saved=saved,drops=row["dropped"])
            assert len([e for _,e in breaks if e=="drop"])==row["dropped"]
            return w,record
        for i in chosen:
            r=visits()[i]
            base,start=take(Notebook(bank,layout(i)),"start")
            base,addition=take(base,"sum")
            variations=[]
            for b in (0,1):
                pivot,change=take(base,"change",b)
                outcome={v:take(pivot,"read",b,v)[1] for v in ALIASES}
                variations.append(dict(change=change,reads=outcome))
            visits_data.append(dict(index=i,novel=r["unseen"],old=r["old"],new=r["new"],
                                    start=start,addition=addition,variants=variations))
    return dict(run=model,practised=trained,summary=summary,visits=visits_data)


def write(root,out,model,chosen,compare):
    assert re.fullmatch(r"[a-z][a-z0-9_]{0,47}",out)
    assert re.fullmatch(r"(rivetbase|drainbase|briefbase|equalres)[123]",model)
    assert len(set(chosen))==len(chosen)>0 and set(chosen)<=set(range(16))
    folder=root/"private_readings"
    folder.mkdir(exist_ok=True)
    page=folder/(out+".html")
    assert not page.exists() and page.resolve().parent==folder
    bank,fp=atlas(root)
    images=Tiles()
    trials=[collection(root,model,after,chosen,images,bank,fp) for after in compare]
    js=json.dumps(dict(trials=trials,**images.payload()),ensure_ascii=True,separators=(",",":"))
    safe=js.replace("<","\\u003c").replace(">","\\u003e").replace("&","\\u0026")
    template=Path(__file__).with_name("jot_reader.html").read_text(encoding="utf-8")
    assert template.count("/*STUDY*/")==1
    with page.open("xb") as f:
        f.write(template.replace("/*STUDY*/",safe).encode())
    print(page.name,page.stat().st_size,len(images.tiles),len(images.pages),digest(page.read_bytes()))
    for group in trials:
        s=group["summary"]
        print(model,group["practised"],s["success"],s["success_complete"],s["both"],s["trio"],s["unsafe"])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("output")
    cli.add_argument("model")
    cli.add_argument("--cases",type=int,nargs="+",default=list(range(16)))
    cli.add_argument("--phase",choices=("before","after","both"),default="both")
    a=cli.parse_args()
    write(a.root,a.output,a.model,a.cases,dict(before=[False],after=[True],both=[False,True])[a.phase])
