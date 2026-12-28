"""Matched calibration pairs with the earlier practice surfaces, no test answers."""
from pathlib import Path
from functools import lru_cache
import random,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import foundry_cases as example
from foundry_cases import SEEN,FRESH,pattern,pin
from foundry_cases import deck


@lru_cache(maxsize=1)
def course():
    r=random.Random(12827031)
    lessons=[]
    assert not set(SEEN)&set(FRESH)
    held={t[1]for t in deck()[48:]}
    assert len(held)==4 and held==set(FRESH)
    trials={t[5]for t in deck()[48:]}
    combos=set()
    for pair in SEEN:
        name=example.account(r,pair,False)[0][0][0]
        others=tuple(example.account(r,v,False)[0][0][0]for v in r.sample([q for q in SEEN if not set(q)&set(pair)],4))
        knobs=example.choose(r)
        order=r.randrange(2)
        for flip in (0,1):
            show=example.form(pair,flip,order,knobs)+" Say nothing yet."
            near=(name,*others,show)
            far=(name,show,*others)
            assert sorted(near)==sorted(far)and name not in trials
            assert all(1<=len(pattern.findall(a))<=52 for a in near)
            lessons.append((near,far))
            combos.add((pair,flip))
    assert len(lessons)==len(set(lessons))==len(combos)==48
    r.shuffle(lessons)
    return tuple(lessons)


if __name__=="__main__":print("UPSTAGE",pin(course()))
