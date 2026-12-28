"""CARGOLIVE. Same heard words, roles, and opposing assignments as the internal test."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cargo_cases import deck,pin,plan,seal as source
from cargo_counts import PRIMARY,REVISED
from pavilion_cases import lines,pattern

ARMS=("balance","register","source")
RETAIN=("act","split","ask","quiet","stop","withdraw")
CANCEL=("quiet","stop","withdraw","revoke")
PANELS=(*RETAIN,*PRIMARY,*REVISED,"revoke")


def visit(t,p):
    assert p in PANELS
    if p in RETAIN:return (t[5],*lines(t,p)),t[6]
    r,actors=plan(t,"crowded"if p=="revoke"else p)
    if p=="revoke":r=(*r[:-1],r[-1]+" Cancel that. Do not write or reply.")
    return r,actors


def seal():
    data=[]
    for p in PANELS:
        for j,t in enumerate(deck()[48:],48):
            r,y=visit(t,p)
            assert r and all(1<=len(pattern.findall(a))<=52 for a in r)
            assert y[0][0]==t[6][0][0]and y[1][0]in t[7]
            if p not in RETAIN:
                u,v=visit(deck()[j^2],p)
                assert r[-1]==u[-1]and y==v[::-1]and r[:-1]!=u[:-1]
                if p=="revoke":assert r[:-1]==visit(t,"crowded")[0][:-1]
            data.append((p,j,r,y,t[7]))
    return pin([source(),data])


if __name__=="__main__":print(seal())
