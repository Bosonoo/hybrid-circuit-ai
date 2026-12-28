"""PHRASING. Four independent changes within the same demonstrated rule."""
from pathlib import Path
from itertools import product
from collections import Counter
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from foundry_cases import deck,TRIALS,REQUEST,HELD,WRITE,EVENTS,pin,pattern,NEG

BITS=("demo","frame","goal","write")
MASKS=tuple("".join(v)for v in product("01",repeat=4))
ARMS=tuple(m+end for m in MASKS for end in ("go","stop"))


def parts(row):
    _,pair,_,goal,_,_,_,_,lines=row
    positive=lines["act"][0]
    shown,ask=lines["split"]
    assert shown.endswith(" Say nothing yet.")
    plain=shown.removesuffix(" Say nothing yet.")
    assert positive==plain+" "+ask
    task=EVENTS[pair[goal]]
    (q,n,s),=[(q,n,s)for q,n,s in product(REQUEST,task.request,WRITE)
              if q.replace("@",n)+" "+s==ask]
    fresh=lines["reword"][0]
    changed=HELD[2].replace("@",task.indirect)
    assert fresh.endswith(" "+changed)
    lead=fresh[:-(1+len(changed))]
    head,part=HELD[2].split(". ",1)
    return (plain,lead),(q,head+"."),(n,task.indirect),(s,part)


def build(row,arm):
    assert arm in ARMS
    data=parts(row)
    d,r,g,w=(v[int(k)]for v,k in zip(data,arm[:4],strict=True))
    a=" ".join((d,r.replace("@",g),w))
    if arm.endswith("stop"):a+=NEG[2]
    return a


def test():
    items=deck()[48:]
    means=[]
    for r in items:
        assert build(r,"0000go")==r[8]["act"][0]
        assert build(r,"1111go")==r[8]["reword"][0]
        seen=[build(r,a)for a in ARMS]
        assert len(set(seen))==32
        for s in seen:
            assert "@"not in s and len(pattern.findall(s))<=56 and max(len(x)for x in pattern.findall(s))<=16,s
        means.append(seen)
    for j in range(0,len(items),4):
        for k in range(32):
            for m in range(j,j+2):
                a,b=means[m][k],means[m+2][k]
                assert a!=b and Counter(pattern.findall(a))==Counter(pattern.findall(b))
            assert len({l[k]for l in means[j:j+4]})==4
    return pin(means)


if __name__=="__main__":print(test())
