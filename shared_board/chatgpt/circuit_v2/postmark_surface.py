"""Private fixture-side raster caching. No actor imports or action policy."""
import argparse
import copy
import json
import sys
from hashlib import sha256
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from visitkeys import reference,FIXTURE
from porthole_practice import board,PRACTICE

import numpy as np


class Frame:
    """One rendered surface per device. Always return a fresh RGB array."""

    def __init__(self,m):
        self.key=None
        self.paper=None
        self.draw=m.ImageDraw.Draw

    def frame(self,d):
        key=(d.page,d.focus,d.shift,d.pressed,d.submitted,d.text,d.sample,d.mode)
        if self.key!=key:
            bg=copy.copy(d)
            bg.x,bg.y=-30.,-30.
            self.paper=bg.frame()
            self.key=key
        img=self.paper.copy()
        pen=self.draw(img)
        for r,color,w in ((8,"white",3),(7,"#bb325a" if d.down else "#1850a0",2)):
            pen.ellipse((d.x-r,d.y-r,d.x+r,d.y+r),outline=color,width=w)
        if d.down:
            pen.ellipse((d.x-2,d.y-2,d.x+2,d.y+2),fill="#bb325a")
        return np.asarray(img)


def check(m,root):
    # Only the simulator test driver can see these keys.
    n=0
    released=0
    counter=sha256()
    rng=np.random.default_rng(2418)
    for j in range(4):
        d=board(m,PRACTICE[j],"cab",j%2,True,16*(j//2))
        d.drop=j%2==0
        raster=Frame(m)
        def compare():
            nonlocal n
            x=raster.frame(d)
            y=np.asarray(d.frame())
            assert np.array_equal(x,y),("raster",j,n)
            n+=1
            counter.update(x.tobytes())
        d.page="lesson"
        compare()
        d.page="answer"
        for k in range(16):
            d.x,d.y=map(float,rng.uniform([0,0],[799,449]))
            d._step(*rng.normal(size=2),float(k%2==0))
            compare()
        for key in ("field","^","^","c","a","b","erase","b","send"):
            d.x,d.y=m.center(d.keys[key]) if key!="field" else m.center(m.FIELD)
            d._step(0.,0.,.95)
            compare()
            d._step(0.,0.,.05)
            compare()
            released+=1
            for _ in range(d.delay):
                d._step(0.,0.,0.)
            compare()
    rec=dict(fixture=FIXTURE,renders=n,inputs=released,hash=counter.hexdigest(),
             code=sha256(Path(__file__).read_bytes()).hexdigest())
    print(rec)
    with (root/"v2postmarkschool"/"render.json").open("x",encoding="ascii") as g:
        json.dump(rec,g)


if __name__=="__main__":
    q=argparse.ArgumentParser()
    q.add_argument("fixture",type=Path)
    q.add_argument("root",type=Path)
    opt=q.parse_args()
    check(reference(opt.fixture),opt.root)
