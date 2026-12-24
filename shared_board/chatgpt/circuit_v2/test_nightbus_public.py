"""NIGHTBUS. Synthetic fixed routes. Reconstruct every answer grade in Python."""
import sys,random,functools
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import grover_cases as c
from test_propername_public import table

ARMS=("self","list","unheard","reset","drop_first","drop_second","random")
LEGS=16
SIZE=114*23
GROUP=23
READ=("runs","choices")
SCORE=("stops","criteria","decisions")


@functools.lru_cache(None)
def trips():
    first=c.deck()[2]
    start=[p for p,_,_ in first for _ in range(23)]
    service=[[s for _,s,_ in first for _ in range(23)],list(range(23))*114]
    r=random.Random(20170416)
    for _ in range(LEGS-2):service.append([r.randrange(23)for _ in range(SIZE)])
    assert len(set(zip(start,*service[:2])))==SIZE
    return start,service


def expected():
    ends={(p,s):u for part in c.deck()for p,s,u in part}
    prior,tasks=trips()
    answers=[]
    for seq in tasks:
        prior=[ends[p,s]for p,s in zip(prior,seq,strict=True)]
        answers.append(prior)
    return answers,ends


def halves(gru,mode):
    assert mode in ("reset","drop_first","drop_second","random")
    size=64 if gru else 128
    if mode=="random":return sorted(random.Random(215333).sample(range(size),size//2))
    if mode=="reset":return list(range(size))
    start=0 if mode=="drop_first"else size//2
    return list(range(start,start+size//2))


def encode(seq):
    return c.code(seq)


def extract(s):
    a=[c.SYMBOLS.index(v)for v in s.replace(".","")]
    assert len(a)==SIZE and s==encode(a)
    return a


def compute(rows,tag,method,first):
    places,tasks=trips()
    targets,lookup=expected()
    correct=[1]*SIZE
    sofar=correct.copy()
    stats=[]
    assert len(rows)==LEGS
    for turn,item in enumerate(rows):
        assert item["leg"]==turn+1
        now=extract(item["stations"])
        ties=extract(item["tie"])
        assert max(now)<23 and max(ties)<=1
        hit=[int(y==a and not t)for y,a,t in zip(targets[turn],now,ties,strict=True)]
        if not turn:
            assert all((c.SYMBOLS[a]if not t else "x")==first[i//23]for i,(a,t)in enumerate(zip(now,ties,strict=True)))
        local=[int(lookup[p,s]==a and not t)for p,s,a,t in zip(places,tasks[turn],now,ties,strict=True)]
        repairs=sum(n and not y for n,y in zip(hit,correct,strict=True))
        spoils=sum(y and not n for n,y in zip(hit,correct,strict=True))
        sofar=[n*s for n,s in zip(hit,sofar,strict=True)]
        robust=sum(all(sofar[k:k+GROUP])for k in range(0,SIZE,GROUP))
        stats.append(dict(**tag,method=method,leg=turn+1,cases=SIZE,right=sum(hit),chain=sum(sofar),
                consistent=sum(local),all_next=robust,repairs=repairs,spoils=spoils,ties=sum(ties)))
        correct=hit
        places=now
    return stats


def check(t):
    def key(r):return r["arm"],r["seed"]
    old={key(r):r for r in table("grover","fits")}
    by=defaultdict(list)
    for z in t["choices"]:by[key(z),z["method"]].append(z)
    allfits=set()
    for h in t["runs"]:
        k=key(h)
        assert k not in allfits and k in old
        if not h["confirmed"]:continue
        allfits.add(k)
        assert h["routes"]==c.seal(trips())and h["base"]==old[k]["again"]
        tag=dict(arm=k[0],seed=k[1])
        first=old[k]["reserved_answers"].replace(".","")
        assert len(first)==114
        for method in ARMS:
            rows=compute(by[k,method],tag,method,first)
            t["stops"].extend(rows)
            whole=int(10*rows[1]["chain"]>=9*SIZE and 10*rows[7]["chain"]>=8*SIZE)
            endpoint=int(all(10*rows[j]["right"]>=8*SIZE for j in (1,7,15)))
            t["criteria"].append(dict(**tag,method=method,two=rows[1]["chain"],eight=rows[7]["chain"],
                        sixteen=rows[15]["chain"],end=rows[15]["right"],whole=whole,endpoint=endpoint))
    assert all(k in allfits and m in ARMS for k,m in by)
    declared={z["arm"]:z["reliable"]for z in table("grover","decisions")}
    for a in c.MODES:
        if a=="shuffled":continue
        def count(variant,method,out):
            return [z[out]for z in t["criteria"]if z["arm"]==variant and z["method"]==method]
        tests=[("self","whole"),("list","endpoint")]
        if not all(len(count(v,m,k))==3 for v in ("shuffled",a)for m,k in tests):continue
        clean=int(declared[a]==1 and not any(count("shuffled","self","whole"))and all(count(a,"self","whole")))
        t["decisions"].append(dict(arm=a,ordinary=declared[a],continuous=clean,
          without_feedback=int(clean and not any(count("shuffled","list","endpoint"))and all(count(a,"list","endpoint")))))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    t=defaultdict(list)
    for name in READ:t[name]=list(table("nightbus",name))
    assert t["runs"]
    check(t)
    for name in SCORE:assert t[name]==list(table("nightbus",name)),name
    print("NIGHTBUS",len(t["runs"]),len(t["choices"]),t["decisions"])
