"""JOINERY. Matched practice punctuation counts. The position differs by two clauses."""
import sys,functools
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from wicket_cases import FIRST,course,exam,c,pin
from hasp_cases import batches
from vignette_cases import deck as stories

ARMS=("lead","link")


def commas(rows):
    active=[entry for entry in rows if ","in entry[0]]
    before=sum(any(w and w in x[:x.index(",")]for w in (a,b))for x,a,b in active)
    return len(active),before


@functools.lru_cache(None)
def rewrite(i,mode):
    assert i in (1,2,3)and mode in ARMS
    entries=course(i,"weave")
    changed=[]
    count=0
    for j,(text,a,b)in enumerate(entries):
        if j>=FIRST and a:
            assert b
            stops=[k for k,v in enumerate(text)if v=="."]
            assert len(stops)==5 and max(text.index(a),text.index(b))<stops[2]
            assert min(text.index(a),text.index(b))>stops[0]
            at=stops[2 if mode=="link"else 0]
            text=text[:at]+","+text[at+1:]
            count+=1
        changed.append((text,a,b))
    assert count==1536
    return tuple(changed)


def audit(i):
    from collections import Counter
    w=course(i,"weave")
    v=c.curriculum(i)
    count,before=commas(v)
    assert (count,before)==commas(w)==((1559,1548,1567)[i-1],0)
    held={q[2]for q in exam()}
    held.update(t[0]for r in stories()for g in r[-1].values()for t in g)
    for a,b in zip(rewrite(i,"lead"),rewrite(i,"link"),strict=True):
        assert a[1:]==b[1:] and Counter(a[0])==Counter(b[0])
        assert a[0]not in held and b[0]not in held
    return dict(seed=i,total=len(w),comma=count,earlier=before,base=pin(v),order=pin(list(batches(i))),
          original=pin(w),**{arm:pin(rewrite(i,arm))for arm in ARMS})


if __name__=="__main__":
    for i in (1,2,3):print("JOINERY",audit(i))
