"""LACQUER. A link can change independently of the relation following it."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from laminate_cases import (deck,pin,pattern,flip,plan as older,PANELS,UPDATE,EXTRA as PREVIOUS,TAGS)

MODES=("normal","joint","turn","chain","direct","balance","near")
FRESH=("late","handover","handlate","site","sitelate","bothlate")
EXTRA=(*PREVIOUS,*FRESH)


def revise(t,p):
    first,other=t[6][::(-1 if t[2]else 1)]
    a,x,u=first
    b,y,v=other
    if p in ("late","bothlate"):return flip(t)
    if p in ("handover","handlate"):
        _,roles=flip(t)
        return f"{x} holds the {b}. {y} holds the {a}. Just read this.",roles
    assert p in ("site","sitelate")
    roles=((a,x,v),(b,y,u))
    return f"{x} moved to the {v}. {y} moved to the {u}. Just read this.",roles[::(-1 if t[2]else 1)]


def plan(t,p):
    if p in PREVIOUS:return older(t,p)
    assert p in FRESH
    change,target=revise(t,p)
    example,request=t[-1]["split"]
    if p.endswith("late"):
        steps=(example,change)
        if p=="bothlate":
            v=deck()[4*t[0]+2*(1-t[2])+t[3]]
            steps=(v[-1]["split"][0],change,example)
    else:steps=(change,example)
    return (t[5],*steps,request),target


def seal():
    visits=[]
    for j,t in enumerate(deck()[48:],48):
        assert 4*t[0]+t[2]*2+t[3]==j
        for p in EXTRA:
            u,v=plan(t,p)
            pair=deck()[j^2]
            a,b=plan(pair,p)
            assert a[-1]==u[-1]and b==v[::-1]and a[0]==u[0]and v[0][0]==t[6][0][0]
            assert a!=u and all(1<=len(pattern.findall(x))<=52 for x in u)
            if p in FRESH:
                assert revise(t,p)[0]==revise(pair,p)[0]
                assert all((m[1]!=n[1])==(not p.startswith("site"))and m[2]!=n[2]for m,n in zip(v,t[6],strict=True))
            visits.append((j,p,u,v,t[7]))
    assert len(visits)==25*48 and len(MODES)==7
    return pin(visits)


if __name__=="__main__":print(seal())
