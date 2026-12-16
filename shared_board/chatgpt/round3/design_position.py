"""After the R3DESIGN score, separate a translated drawing from a different one."""
from pathlib import Path
import sys
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from design_test import TAGS,CODE,OUT,read,write,Board,strokes


def relative(marks):
    x=min(a for a,b in marks)
    y=min(b for a,b in marks)
    return {(a-x,b-y) for a,b in marks},x,y


def inspect(t):
    line=t["turns"][-1]["trace"]
    ink={(x,y) for x,y,j in line if j is not None}
    w=Board(t["salt"],t["page"])
    gold={(16+int(i)%16,16+int(i)//16) for i in np.flatnonzero(w.bits[t["which"]])}
    expected,u,v=relative(gold)
    seen,x,y=relative(ink) if ink else (set(),0,0)
    return dict(contacts=len(ink),strokes=len(strokes(line)),equal=int(ink==gold),
                shape=int(expected==seen),dx=x-u,dy=y-v)


if __name__=="__main__":
    table=[]
    for tag in TAGS:
        d=read(OUT/CODE/(tag+"_test.json"))
        for t in d["tests"]:
            table.append(dict(model=tag[0],seed=tag[1],page=t["page"],salt=t["salt"],
                     style="demo" if t["example"] else t["motion"],which=t["which"],**inspect(t)))
    write(OUT/CODE/"placement.csv",table)
