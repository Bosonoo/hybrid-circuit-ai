"""CROSSWALK. Keep one group per purpose, ask both questions in both reply orders."""
from pathlib import Path
from collections import Counter
from functools import lru_cache
from itertools import product
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import proscenium_cases as earlier
from glossary_cases import LEX,FRAMES,words,pin

ARMS=("joint","relay","reader","both")
READERS=("reader","both")
COUPLED=("relay","both")
BRIDGE=tuple(earlier.optical())
FORMS=("rather","over")
DESIGN=tuple(product(range(6,12),range(2),range(2),range(2)))
STAGES=("facts","account","route","withdraw","story","place")


def statement(request,j,t,quiet):
    rejected,live=tuple(FRAMES.values())[j-6]
    pair=LEX[1][t]
    clauses=(rejected+' "'+pair[1-quiet]+'."',live+' "'+pair[quiet]+'."')
    return request+" "+" ".join(clauses[::1-2*int(j in (6,9,11))])


def vary(x,kind,withdraw_first):
    prompt,=[line for role,line in x["turns"] if role=="story"]
    out=[]
    for role,line in x["turns"]:
        if role=="story":continue
        if role=="withdraw":
            for wait in (withdraw_first,1-withdraw_first):
                out.append(("withdraw" if wait else "story",statement(prompt,x["j"],kind,wait)))
        else:out.append((role,line))
    return dict(x,turns=out)


@lru_cache(None)
def deck(i):
    base=earlier.deck(i)
    return [base[n] for n in BRIDGE]+[vary(base[4*j+2+far],t,f) for j,t,far,f in DESIGN]


def group(n):
    if 0<=n<12:return "bridge",BRIDGE[n],0
    j,t,far,withdraw_first=DESIGN[n-12]
    return FORMS[t],4*j+2+far,1-withdraw_first


def audit(i):
    a=deck(i)
    assert len({pin(x["turns"])for x in a})==len(a)==60
    assert len({v["j"]for v in a})==12
    for n,x in enumerate(a):
        form,prior,wait=group(n)
        source=earlier.deck(i)[prior]
        assert x["j"]==source["j"] and x["key"]==source["key"]
        assert x["first"]==source["first"]
        assert [v for v in x["turns"]if v[0]not in ("withdraw","story")]==[
               v for v in source["turns"]if v[0]not in ("withdraw","story")]
        for k,line in x["turns"]:
            assert k in STAGES and line.isascii() and len(line)<=256 and 0<len(words(line))<=52
        if n<12:
            assert x==source
            continue
        statements=[(k,u)for k,u in x["turns"]if k in ("withdraw","story")]
        assert [k for k,u in statements]==["withdraw","story"][::1-2*wait]
        assert statements==[(k,u)for k,u in a[n^1]["turns"]if k in ("withdraw","story")][::-1]
        q,r=[s for k,s in statements]
        assert q!=r and Counter(words(q))==Counter(words(r)) and len(q)==len(r)
        parts=[s.split('"')for s in (q,r)]
        assert len(parts[0])==5 and parts[0][::2]==parts[1][::2] and parts[0][1::2]==parts[1][1::2][::-1]
        opp=a[n^2]
        assert x["endpoint"]!=opp["endpoint"]
        assert all(k==u and (s!=v)==(k=="route") for (k,s),(u,v)in zip(x["turns"],opp["turns"],strict=True))
    return pin((a,DESIGN,BRIDGE,ARMS,READERS,COUPLED))


if __name__=="__main__":
    for i in (1,2,3):print("CROSSWALK",i,audit(i))
