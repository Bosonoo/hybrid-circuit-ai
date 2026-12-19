"""ENVELOPE training lines and unseen balanced roles. No actor code."""
from pathlib import Path
import argparse
import sys
import json
import random
import hashlib

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
from parcel_world import CHARS,PRACTICE,HELD,OBJECTS,TRANSFER,KEPT,Q,paint,mark
from visitkeys import reference,FIXTURE


ALPHA=CHARS+" "
BAND=576
LINES=2048
XY=((72,185),(72,234),(48,106))
SPEC=((29,True,255),(26,False,255),(26,True,243))


def practice():
    r=random.Random(925391)
    for j in range(LINES):
        a,b,c=(q.title() for q in r.sample(PRACTICE,3))
        o,p=r.sample(OBJECTS,2)
        # Lexical coverage of the panel forms. No held name or incoming raster.
        yield tuple(paint(s,a,b,c,o,p) for s in (
            TRANSFER[2+j%2],KEPT[0],Q[j%3][0]))


def train_row(f,font,line,bg):
    paper=f.Image.new("RGB",(BAND,40),(bg,bg,bg))
    pen=f.ImageDraw.Draw(paper)
    pen.text((8,20),line,font=font,fill=f.INK,anchor="lm")
    starts=[round(pen.textlength(line[:i],font=font))+8 for i in range(len(line))]
    assert starts[-1]+12<BAND
    target=np.zeros(BAND,np.uint8)
    for token,loc in zip(line.lower(),starts):
        assert not target[loc+2:loc+6].any()
        target[loc+3:loc+6]=ALPHA.index(token)+1
    return np.asarray(paper)[:,:,1],target


def build(f,root):
    folder=root/"v2envelopeschool"
    folder.mkdir()
    fonts=[f.font(sz,bold) for sz,bold,bg in SPEC]
    paper=np.zeros((3*LINES,40,BAND),np.uint8)
    onsets=np.zeros((len(paper),BAND),np.uint8)
    for j,story in enumerate(practice()):
        for k,s in enumerate(story):
            paper[3*j+k],onsets[3*j+k]=train_row(f,fonts[k],s,SPEC[k][-1])
    archive=folder/"school.npz"
    with archive.open("xb") as out:
        np.savez(out,paper=paper,onsets=onsets)
    record=dict(lines=len(paper),letters=int((onsets>0).sum()//3),shape=list(paper.shape),
                raster=mark(paper),onsets=mark(onsets),fixture=FIXTURE,
                array=hashlib.sha256(archive.read_bytes()).hexdigest())
    with (folder/"receipt.json").open("x") as h:
        json.dump(record,h)
    print(record["lines"],record["letters"],record["raster"])


def groups():
    r=random.Random(24711443)
    for fresh in (False,True):
        names=r.sample(HELD,48)
        for j in range(16):
            seq=3*j
            layout=731937+367*j+104729*int(fresh)
            yield dict(fresh=fresh,group=j,layout=layout,receive_form=bool(j%2),
                       left=bool(j//2%2),delay=16*(j//4%2),drop=bool(j//4%2),
                       rename=names[seq:seq+3] if fresh else None)


def create(f,plan,rev,idx):
    key=("giver","receiver","other")[idx]
    trial=f.Desk(seed=plan["layout"],reverse=bool(rev),receive_form=plan["receive_form"],ask=key,
                 response="type",delay=plan["delay"],shuffle=True,left=plan["left"],drop_first=plan["drop"])
    if plan["rename"]:
        # Generate a different visual lesson with the same grammar.
        # The originals remain unchanged on disk.
        x,y,c=plan["rename"]
        a,b=(y,x) if rev else (x,y)
        trial.lesson=paint(TRANSFER[3 if plan["receive_form"] else 2],a.title(),b.title(),c.title(),"star","moon")
        trial.extra=paint(KEPT[0],a.title(),b.title(),c.title(),"star","moon")
        trial._gold=(a,b,c)[idx]
    return trial


if __name__=="__main__":
    q=argparse.ArgumentParser()
    q.add_argument("fixture",type=Path)
    q.add_argument("root",type=Path)
    a=q.parse_args()
    build(reference(a.fixture),a.root)
