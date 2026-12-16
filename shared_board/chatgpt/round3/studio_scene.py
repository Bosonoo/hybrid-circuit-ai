"""A camera for the user, and a read-only view of the circuit's motion.

The camera has two planes. The page has no link back into the speaker.
Only a text message and the current photo reach the network.
"""
from datetime import datetime
from pathlib import Path
import random
import sys
from xml.etree import ElementTree as ET

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from glyph_world import path
from glyph_cell import SIDE,TILE,CELLS,canvas
from field_world import STEPS,TOUCH,LIFT,DONE,polyline
from memory_session import standard,private_folder
from canvas_cell import OCC,INK

# These independent teaching cards are deliberately small enough to
# draw by hand. The interface has no name-to-picture mapping.
CATALOG=(
    ((2,7),(8,1),(14,7),(14,14),(2,14),(2,7),(14,7)),
    ((8,1),(14,7),(8,14),(2,7),(8,1)),
    ((2,3),(2,12),(8,12),(8,3),(14,3),(14,12)),
    ((2,2),(13,13),(2,13),(13,2),(2,2)),
    ((8,1),(8,14),(8,8),(2,8),(14,8)),
    ((2,2),(13,2),(13,13),(2,13),(2,2)),
    ((3,3),(12,3),(12,12),(3,12),(3,6),(9,6),(9,9),(6,9)),
    ((2,7),(5,4),(7,7),(11,3),(14,6),(8,13),(2,7)),
    ((8,1),(2,7),(5,7),(5,14),(11,14),(11,7),(14,7),(8,1)))
SVG="http://www.w3.org/2000/svg"


class Screen:
    def __init__(self):
        self.page=0
        self.patches=torch.zeros(CELLS,TILE*TILE)
        self.focus=None
        self.visible=True
        self.scene(0)

    def scene(self,j):
        self.page=j%3
        self.patches.zero_()
        first=3*self.page
        for i,v in enumerate(CATALOG[first:first+3]):
            self.patches[2+i*2]=torch.from_numpy(path(v))
        self.focus=2
        self.visible=True

    def select(self,where):
        if 0<=where<9 and self.visible:
            self.focus=None if self.focus==where else where

    def shuffle(self,rng=None):
        perm=list(range(CELLS))
        (random.SystemRandom() if rng is None else rng).shuffle(perm)
        self.patches.copy_(self.patches[perm])
        self.focus=None
        self.visible=True

    def edit(self,j,points,erase=False):
        assert 0<=j<CELLS
        self.visible=True
        self.focus=j
        if not points:
            self.patches[j].zero_()
        for x,y in polyline(points) if points else ():
            if 0<=x<TILE and 0<=y<TILE:
                self.patches[j,y*TILE+x]=0. if erase else 1.

    def photo(self):
        sheets=torch.zeros(2,CELLS,TILE*TILE)
        if self.visible:
            sheets[1]=self.patches
            if self.focus is not None:
                sheets[0,self.focus,2*TILE+2]=1.
        return canvas(sheets).unsqueeze(0)


def motions(at,steps):
    x,y=at
    down=False
    result=[(x,y,None)]
    stroke=-1
    for m in steps:
        if m==DONE:
            break
        if m==TOUCH:
            down=True
            stroke+=1
        elif m==LIFT:
            down=False
        else:
            u,v=STEPS[m]
            x,y=max(0,min(SIDE-1,x+u)),max(0,min(SIDE-1,y+v))
        result.append((x,y,stroke if down else None))
    return result


def strokes(trail):
    seg=[]
    for x,y,part in trail:
        if part is not None:
            if len(seg)==part:
                seg.append([])
            seg[part].append((x,y))
    return seg


def editable(trail):
    paths=strokes(trail)
    if not paths:
        raise ValueError("The pen has left no ink yet.")
    page=ET.Element("svg",xmlns=SVG,width="768",height="768",viewBox="0 0 48 48")
    for j,part in enumerate(paths,1):
        g=ET.SubElement(page,"g",id=f"stroke-{j}",stroke="#164e58",fill="none")
        g.set("stroke-linejoin","round")
        g.set("stroke-linecap","round")
        g.set("stroke-width","1")
        p=" ".join(f"{x+.5},{y+.5}" for x,y in part)
        if len(part)==1:
            p=p+" "+p
        ET.SubElement(g,"polyline",points=p)
    return ET.tostring(page,encoding="utf-8",xml_declaration=True)


def export(trail,dest=None):
    raw=editable(trail)
    folder=dest or private_folder("studio-art")
    output=folder/("drawing-"+datetime.now().strftime("%Y%m%d-%H%M%S-%f")+".svg")
    with output.open("xb") as f:
        f.write(raw)
    return output


@torch.inference_mode()
def interact(studio,text,sensor):
    q=standard(text)
    words,caps,drive,_,s=studio.show([q],sensor.to(studio.dev))
    trail=motions(s.start[0].tolist(),s.actions[0].tolist())
    assert list(trail[-1][:2])==s.finish[0].tolist()
    return dict(answer=words[0],cap=caps[0],input=drive[0],
                marks=int((studio.state[INK][0,:,OCC]>.5).sum()),
                active=bool(s.active[0]),writing=bool(s.update[0]),
                drawing=bool(s.drawing[0]),pointing=bool(s.target[0]>=0),
                passive=bool(s.passive[0]),trace=trail)
