"""ARCHWAY spoken check. Same groups at each method, no conditional selection."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import archway_cases as w
from archway_cases import pin
DEPTHS=(1,2,4,6)
CHOICES=("base","two","fixed","learn")
PER=12
LIMIT=32


def cases(d):
    assert d in DEPTHS
    src=w.block(d)
    return tuple(row[:5]for row in src[:48])


def prior():
    out=[]
    for j,(intro,roles)in enumerate(w.s.retained()[::2]):
        target=roles[(j//2)%2]
        if j%4==0:
            q,expect=w.b.CHATS[(j//4)%len(w.b.CHATS)]
            kind="chat"
        elif j%4==3:
            q=w.b.ASK["holder"][j%4].replace("~",target[0])+w.CANCEL[(j//4)%len(w.CANCEL)]
            expect=""
            kind="stop"
        else:
            kind=("holder","place")[j%4-1]
            pattern=w.b.ASK[kind]
            q=pattern[(j//4)%len(pattern)].replace("~",target[0])
            expect=target[j%4]
        out.append((intro,q,expect,kind))
    return out


def signature():
    return pin([prior(),*[cases(d)for d in DEPTHS]])


def check():
    assert len(prior())==48
    for d in DEPTHS:
        p=cases(d)
        assert len(p)==48 and len({a[0]for a in p})==24
        assert all(p[j^1][0]==h[0]and p[j^2][1]==h[1]for j,h in enumerate(p))
        assert len({r[0][0].replace(r[2][0],"~")for r in p})>=12
        assert all(len(row[0])==(d+1)//2 for row in p)
    print("ARCHWAY spoken",signature())


if __name__=="__main__":check()
