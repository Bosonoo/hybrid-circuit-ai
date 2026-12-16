"""Verify the held prompts, paired scenes and forced switch. No model results."""
from pathlib import Path
import re
import sys
import torch
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from way_world import (Pairs,N,PAIRS,SALTS,WALK,HELD,paths,VECTORS)
from stance_lessons import lesson,words


def walk(d,x,y):
    choices=[(u,v) for u,v in VECTORS if d[y+v,x+u]==d[y,x]-1]
    assert len(choices)==1
    return choices[0]


def check():
    torch.set_num_threads(1)
    for salt in SALTS:
        w=Pairs(salt)
        for i in range(N):
            for k in ("gate","trade","sealed","missing","black"):
                u,v=w.worlds(k,i)
                d=paths(u)
                if k in ("sealed","missing"):
                    assert d[24,24]==-1
                    continue
                a,b=24,24
                for _ in range(WALK):
                    x,y=walk(d,a,b)
                    a+=x
                    b+=y
                assert d[b,a]==12
                after=paths(v)
                assert after[b,a]==dict(gate=20,trade=52,black=-1)[k]
                if k!="black":
                    assert walk(after,a,b)==(-x,-y)
                if k=="gate":
                    first=walk(d,24,24)
                    twin=paths(w.worlds(k,(i+PAIRS)%N)[0])
                    assert walk(twin,24,24)==tuple(-t for t in first)
        print(salt,w.stamp,"paths and changes verified")
    masks=[" ".join(words(q.format(a="blankterm"))).replace("blankterm","[a-z]+") for q in HELD]
    match=re.compile("(?:"+"|".join(masks)+")")
    for seed in (1,2,3):
        rows,_=lesson(seed)
        seen={" ".join(words(e.text)) for row in rows for e in row}
        overlap=sorted(q for q in seen if match.fullmatch(q))
        print(seed,len(seen),len(overlap),overlap[:2])
        assert not overlap


if __name__=="__main__":
    check()
