"""R3CANVAS. Only the text of this turn and the two sensor planes enter."""
import argparse
import json
from pathlib import Path
import sys
import time

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from canvas_cases import (Visit,N,PAIRS,SALTS,STYLES,STAGES,FIRST,LAST,retained)
from canvas_runtime import Studio,weights,TAGS,CODE,INK,checksum
from canvas_cell import REST,HOME,OUT,DONE,LIMIT
from slow_contact import Individual
from glyph_cell import SOUND,OCC
from spelling_test import proof

MOTION="jklmnopqrsz"
assert MOTION[DONE]=="z" and len(MOTION)==11
CONTROLS=("cross","mute","blind")


def save(path,data):
    path.parent.mkdir(exist_ok=True,parents=True)
    text=json.dumps(data,allow_nan=False,ensure_ascii=True,separators=(",",":"))
    path.write_text(text+"\n",encoding="utf8",newline="\n")


def compress(t):
    return ["".join(MOTION[c] for c in row).rstrip("z") for row in t.tolist()]


def capture(session):
    return tuple(v.clone() for v in session.all_numeric())


def rewind(session,copy):
    for current,value in zip(session.all_numeric(),copy,strict=True):
        current.copy_(value)


def say(s,lines,photo=None):
    answers,caps,phrases,address,signal=s.show(lines,photo)
    flags={k:v.tolist() for k,v in signal._asdict().items() if k!="actions"}
    return dict(**flags,actions=compress(signal.actions),words=answers,cap=caps,
                stimulus=phrases,context=address.tolist())


def visit(s,w,extended):
    s.begin(w.origin.to(s.dev))
    rgb=w.items.rgb.to(s.dev)
    result={}
    snap=None
    for condition in (("normal",*CONTROLS) if extended else ("normal",)):
        if condition=="blind":
            s.begin(w.origin.to(s.dev))
        if condition in ("cross","mute"):
            rewind(s,snap)
            if condition=="cross":
                q=s.state[INK][:,:,SOUND:OCC]
                q.copy_(q.roll(PAIRS,0))
                assert torch.equal(s.state[INK][:,:,:SOUND],snap[INK][:,:,:SOUND])
            else:
                s.state[INK][:,:,:SOUND].zero_()
        a=0 if condition in ("normal","blind") else FIRST
        b=len(STAGES) if condition=="normal" else LAST
        rows=[]
        for t in range(a,b):
            if extended and condition=="normal" and t==FIRST:
                snap=capture(s)
            frame=rgb[:,t]
            if condition=="blind" and t<3:
                frame=frame.clone()
                frame[:,0]=0.
            rows.append(say(s,w.ask(t),frame))
        result[condition]=rows
    return dict(proof=w.stamp,tries=result)


def old_task(s,ref,w,salt):
    # A whole ordinary conversation while the new links are actually lit.
    # Give the baseline only the ordinary messages.
    panel=retained(salt)
    ref.clear()
    s.begin(w.origin.to(s.dev))
    intro=[say(s,w.ask(t),w.items.rgb[:,t].to(s.dev)) for t in range(3)]
    ready=(s.state[INK][:,:,OCC]>.5).sum(-1).tolist()
    records=[]
    base=[]
    for j in range(48):
        lines=[q[j][0] for q in panel]
        records.append(say(s,lines))
        words,cap,_=ref.respond(lines)
        base.append(dict(words=words,cap=cap))
    return dict(proof=proof(panel),intro=intro,ready=ready,older=base,now=records)


@torch.inference_mode()
def run(tag,dev,studio=Studio,code=CODE,kind="U",styles=STYLES,salts=SALTS,cases=Visit,
        additional=None):
    start=int(time.time())
    base=weights(int(tag[-1]))
    s=studio(tag,N,dev,kind=kind,source=base)
    ref=Individual(tag,N,dev,source=base)
    for k in ("router","ear","bridge"):
        assert checksum(getattr(s.model,k))==checksum(getattr(ref.model,k))
    root=OUT/code
    path=root/(tag+"_test.json")
    header=dict(tag=tag,version=code,models=s.parts,kind=kind,bytes=s.size,
                drive=s.model.neutral)
    doc=dict(**header,started=start,panels={},retention={})
    if path.exists():
        doc=json.loads(path.read_text(encoding="utf8"))
        assert all(doc[k]==z for k,z in header.items())
    for salt in salts:
        for style in styles:
            key=f"{salt}_{style}"
            w=cases(salt,style)
            if key not in doc["panels"]:
                doc["panels"][key]=visit(s,w,style=="long")
                save(path,doc)
                print(tag,key,"visits",int(time.time())-start,flush=True)
            if style=="long" and str(salt) not in doc["retention"]:
                doc["retention"][str(salt)]=old_task(s,ref,w,salt)
                save(path,doc)
                print(tag,key,"retention",int(time.time())-start,flush=True)
        if additional is not None:
            additional(s,doc,salt)
            save(path,doc)
    doc["ended"]=int(time.time())
    save(path,doc)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--jobs",nargs="+",choices=TAGS,required=True)
    opt=cli.parse_args()
    torch.set_num_threads(1)
    for tag in opt.jobs:
        run(tag,opt.device)
