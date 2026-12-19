"""Reconstruct the private BALLAD seed 1 visual desk from its hashed action tapes.

The self-contained reader contains private glyphs and complete generated replies.
It cannot send device input or open files. Keep outside source control.
"""
import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import sys
import zlib
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from longhand_panel import HTML
from ribbon_repeat import SECOND,audit,trace
from ribbon_cases import questions,scene,stamp,limit
from ribbon_world import Editor
from keyway_world import BASE,UPPER,atlas


def dig(data):
    return sha256(data).hexdigest()


def packed(array):
    return base64.b64encode(zlib.compress(array.tobytes(),6)).decode("ascii")


def read(root,bank,phase):
    name=phase+"0"
    rec,visible,tape=trace(root/SECOND,name)
    doc=root/"v2ribbondirectballadlarge1"/("desk0"+phase+".json")
    direct=json.loads(doc.read_bytes())
    answer=doc.with_suffix(".private").read_bytes()
    assert dig(answer)==direct["sha256"] and direct["mask"] and direct["config"]["packet"]==stamp()
    wanted=json.loads(answer)[0]["text"]
    assert rec["branch"]==phase and rec["turn"]==0
    assert rec["draws"]<=limit(phase,0)[0] and rec["restart"] and rec["withdrawn"]
    question=questions(0,phase)[0]
    w=Editor(bank,scene(phase,0),question)
    n=len(tape)
    frames=np.zeros((4,n+1),dtype="<u2")
    drops=[]
    checks={}
    def grab(t):
        state=int(w.down)+2*int(w.shift)+4*int(w.focus)+8*int(w.done)+16*int(bool(w.pending))
        frames[:,t]=round(w.x),round(w.y),state,len(w.text)
        if t in (0,rec["pause"],n//2,n-32,n) or (drops and t==drops[0]):
            checks[t]=dig(w.frame().tobytes())
    grab(0)
    for t,action in enumerate(tape,1):
        w.step(action)
        if w.dropped>len(drops):
            drops.append(t)
        grab(t)
    assert checks[0]==rec["first"] and w.text==visible.decode("ascii")
    assert len(w.text)==rec["ink"] and w.typed==rec["typed"] and w.row==rec["lines"]
    assert w.dropped==rec["dropped"] and w.attempts==rec["presses"]
    assert w.missed==rec["misses"] and int(w.done)==rec["submitted"]
    assert w.text==wanted and w.done==(direct["rows"][0]["end"]=="end")
    assert not w.early and not w.pending and not w.down and not w.wrong_field and not w.missed
    assert (w.done and w.send==w.text and rec["clean"]) or (not w.done and rec["exhausted"])
    return dict(question=question,keys=w.drawn,places=w.spots,enter=w.enter,text=w.text,
                n=n,trace=packed(frames),phase=phase,checks=checks,words=direct["rows"][0]["words"],
                dropped=drops,pause=rec["pause"],submitted=w.done,draws=rec["draws"],
                lines=w.row,attempts=w.attempts,evidence=rec["trace"])


def build(root):
    verified=audit(root)
    assert {"long","short"}<=set(r["branch"] for r in verified)
    bank,proof=atlas(root)
    conf=json.loads((root/SECOND/"settings.json").read_bytes())
    assert conf["packet"]==stamp() and conf["bank"]==proof and conf["run"]=="balladlarge1"
    views=[read(root,bank,k) for k in ("long","short")]
    data=dict(views=views,lower=BASE,upper=UPPER,ink=packed(255-bank[0]))
    payload=json.dumps(data,separators=(",",":"),ensure_ascii=True).replace("<","\\u003c")
    out=root/"private_readings"/"longhand.html"
    assert not out.resolve().is_relative_to(Path(__file__).resolve().parent)
    out.parent.mkdir(exist_ok=True)
    page=HTML.replace("__PAYLOAD__",payload).encode()
    if out.exists():
        assert out.read_bytes()==page
    else:
        with out.open("xb") as f:
            f.write(page)
    for v in views:
        print(v["phase"],v["n"],len(v["text"]),v["words"],len(v["dropped"]),v["submitted"])
    print(out.name,len(page),dig(page))


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    build(cli.parse_args().root.resolve())
