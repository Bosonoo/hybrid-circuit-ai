"""WAYSTATION. Vary steps and stored load independently, with one common set of proposed actions."""
from pathlib import Path
import random,sys
from functools import lru_cache
sys.path.insert(0,str(Path(__file__).resolve().parent))
from roundabout_cases import source,pin,oracle

SEED=948559
ARMS=("advance","letter","blend","shuffled","sharper")
WIDTH=(16,24)
LENGTH=(4,6)
TESTS=tuple((v,d,k)for v in ("plain","shift")for d in LENGTH for k in WIDTH)
PAIRS=32


def worlds(style,density,length,n):
    assert (style,length,density)in TESTS and n in range(PAIRS)
    r=random.Random(SEED+7907*n+2137*int(style=="shift"))
    old=source.old
    fresh=style=="shift"
    start=r.sample(source.FRESH if fresh else old.STAGES[0],2)
    end=r.sample(source.PLACES if fresh else old.ENDS,3)
    middle=[r.sample(stage,2)for stage in old.STAGES[1:6]]if not fresh else [
        list(a)for a in zip(*[iter(r.sample((*old.ALIAS,*source.INTER),10))]*2)]
    block=set(start+end+sum(middle,[]))
    pool=sorted(source.holdout()-block)
    fill=r.sample(pool,32)
    # Use the same two prefixes and terminal words at both loads. Two positions
    # inside the longer paths are absent in the shorter condition.
    tracks=[(start[j],*(v[j]for v in middle[:length-1]),end[j])for j in (0,1)]
    main=[(a,b)for track in tracks for a,b in zip(track,track[1:])]
    other=[(fill[0],end[2])]+list(zip(fill[1::2],fill[2::2]))
    active=main+other[:density-len(main)]
    assert len(active)==density
    order=main+other
    r.shuffle(order)
    active=[v for v in order if v in active]
    twin=[(left,endpt)for left,right in active
          for endpt in [middle[1][1]if left==middle[0][0]else middle[1][0]if left==middle[0][1]else right]]
    return [(v,start,end)for v in (active,twin)]


@lru_cache(None)
def block(style,length,density):
    return tuple(x for j in range(PAIRS)for x in worlds(style,density,length,j))


def paths(facts,menu):
    by=dict(facts)
    lines=[]
    for start in menu:
        v=[start]
        while v[-1]in by:
            assert by[v[-1]]not in v
            v.append(by[v[-1]])
        lines.append(v)
    return lines


def seal():
    schedules=[];seen=set()
    for s,d,k in TESTS:
        for j,(facts,menu,goal)in enumerate(block(s,d,k)):
            other,m,g=block(s,d,k)[j^1]
            twin=block(s,d,40-k)[j]
            assert menu==m==twin[1] and goal==g==twin[2]
            assert sorted(sum(facts,()))==sorted(sum(other,()))
            assert sum(y!=z for (x,y),(_,z)in zip(facts,other,strict=True))==2
            assert all(a==b for (a,_),(b,_)in zip(facts,other,strict=True))
            assert len(dict(facts))==len(set(b for a,b in facts))==k
            assert len(set(sum(facts,())))==2*k-2*(d-1)
            assert paths(facts,menu)==paths(*twin[:2])
            if k==16:assert facts==[v for v in twin[0]if v in facts]
            for t,q in enumerate(goal):
                assert oracle(facts,menu,q)==((1+((j%2)^t),d)if t<2 else (0,0))
            phrases=source.text(facts,"in")
            assert pin(phrases)not in seen and len(phrases)==k//4
            seen.add(pin(phrases))
            schedules.append((s,d,k,j,facts,menu,goal,phrases))
    assert len(schedules)==512
    return pin(schedules)


if __name__=="__main__":print(seal())
