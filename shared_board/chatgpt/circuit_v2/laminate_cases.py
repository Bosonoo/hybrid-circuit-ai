"""LAMINATE. Delayed use, a real replacement, and an independent change of tool consequences."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import placardr_cases as c
from foundry_cases import deck,pin,pattern
from inscription_counts import PANELS

MODES=("normal","global","source","inlet","spare","joint","reverse")
UPDATE=("echo","replace","revision","dual")
EXTRA=(*PANELS,*UPDATE)
TAGS=("internal","tool","actor","site","whole","later","swap","both","address","readable","stale","other","bad")


def flip(t):
    # Confirmed reassignment of both objects. Same people and places.
    a,b=t[6]
    old=t[5]
    assert a[0]!=b[0]and old.split().count("_")==0
    import re
    def replace(match):
        return b[0]if match.group(0)==a[0]else a[0]
    fresh,n=re.subn(r"\b("+a[0]+"|"+b[0]+r")\b",replace,old)
    assert n==2 and fresh!=old
    roles=((a[0],*b[1:]),(b[0],*a[1:]))
    return fresh,roles


def plan(t,p):
    if p in PANELS:return (t[5],*c.ask(t,p)),t[6]
    assert p in UPDATE
    j=4*t[0]+t[2]*2+t[3]
    roles=t[6]
    rev=p in ("dual","revision")
    changed=p in ("replace","dual")
    first=deck()[j^2]if rev else t
    assert first[5]==t[5]
    fresh,new=flip(t)
    args=[t[5]]
    if changed:args.append(fresh)
    args.append(first[-1]["split"][0])
    if rev or p=="echo":args.append(t[-1]["split"][0])
    args.append(t[-1]["split"][1])
    return tuple(args),new if changed else roles


def seal():
    visits=[]
    for j,t in enumerate(deck()[48:],48):
        assert j==4*t[0]+2*t[2]+t[3]
        for p in EXTRA:
            lines,target=plan(t,p)
            u,y=plan(deck()[j^2],p)
            assert u[-1]==lines[-1]and y==target[::-1]and t[7]==deck()[j^2][7].replace(target[0][0],target[1][0])
            assert all(1<=len(pattern.findall(x))<=52 for x in lines)
            if p in ("revision","dual"):assert lines[-3]!=lines[-2]
            if p=="echo":assert lines[-3]==lines[-2]
            if p in ("replace","dual"):assert target[0][1]!=t[6][0][1]and target[1][2]!=t[6][1][2]
            visits.append((j,p,lines,target,t[7]))
    assert len(visits)==19*48
    return pin(visits)


if __name__=="__main__":print(seal())
