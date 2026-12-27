"""KINSHIP. Identical names, tools, effects and per-person exposure at every step."""
from pathlib import Path
from collections import Counter
from itertools import combinations,chain
import random,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from crewcallr_cases import flatten,marginals,c

SEED=30953351
VERSIONS=("islands","circle","mixed")
VARIANTS=27
SPLITS=("practice","monitor","independent","other")
TOOLS=[(a,b)for a,b in combinations(range(9),2)if a//3!=b//3]
assert len(TOOLS)==VARIANTS


def plan(seed):
    assert seed in (1,2,3)
    rng=random.Random(SEED+43*seed)
    names=rng.sample(range(9),9)
    edges={k:[tuple(sorted((a,names[(i+k)%9])))for i,a in enumerate(names)]for k in (1,2,3,4)}
    assert Counter(sum(edges.values(),[]))==Counter(combinations(range(9),2))
    tools=rng.sample(TOOLS,27)
    return names,edges,tools


def make(seed):
    _,e,pairs=plan(seed)
    courses={}
    for name,(k,m)in zip(VERSIONS,((3,3),(1,1),(3,1)),strict=True):
        courses[name]=[[(pair,t1)for pair in e[k]]+[(pair,t2)for pair in e[m]]
            for t1,t2 in zip(pairs,pairs[1:]+pairs[:1])]
    return courses


def curriculum(i):
    rng=random.Random(SEED+7771*i)
    order=list(chain.from_iterable(rng.sample(range(27),27)for _ in range(1+c.N//27)))[:c.N]
    assert len(order)==c.N and sorted(set(Counter(order).values()))==[1185,1186]
    return order


def panels(i,name,material):
    _,e,pairs=plan(i)
    monitor=list(zip(e[2],pairs[:9]))
    full=lambda k:[(team,t)for team in e[k]for t in pairs]
    reserved=full(4)
    other=[item for item in full(2)if item not in monitor]
    groups=[material[name][0],monitor,reserved,other]
    return [flatten(v)for v in groups]


def audit(i,courses):
    def record(groups):
        linked=Counter((p,t)for pair,tools in groups for p in pair for t in tools)
        actors=Counter((p,tools)for pair,tools in groups for p in pair)
        return linked,actors,marginals(groups)
    previous=[record(g)for g in courses["islands"]]
    order=curriculum(i)
    results={}
    for name in VERSIONS:
        sets=panels(i,name,courses)
        assert [len(v)for v in sets]==[288,144,3888,3744]
        groups=courses[name]
        assert [record(g)for g in groups]==previous
        for g in groups:
            assert len(set(g))==len(g)==18
            assert Counter(v for pair,t in g for v in pair)==Counter({j:4 for j in range(9)})
        allgroups=sorted(set(chain.from_iterable(groups)))
        n=486 if name=="mixed"else 243
        assert len(allgroups)==n
        assert len({pair for pair,t in allgroups})==n//27
        assert set(t for pair,t in allgroups)==set(TOOLS)
        assert len(record(allgroups)[0])==81
        train=flatten(allgroups)
        exam=sum(sets[1:],[])
        assert len({q for q,_ in train+exam})==len(train)+len(exam)
        assert Counter(v for pair,t in allgroups for v in pair)==Counter({j:n*2//9 for j in range(9)})
        results[name]=dict(groups=n,examples=len(train),plans=c.seal(groups),order=c.seal(order),
            seed_names=c.seal(plan(i)[0]),tests=c.seal(sets[1:]),train=c.seal(sets[0]),seen=c.seal(train))
    assert len({v["tests"]for v in results.values()})==1
    return results


def marks(curve,scores):
    m=c.marks(curve,dict(binding=scores["independent"],outside=scores["other"]))
    s=scores["independent"]
    a=scores["trained"]
    teach=int(a["hit"]*100>=99*2*a["den"])
    general=int(s["both"]*10>=9*s["den"] and s["groups"]*80>=7*s["den"])
    return dict(mastery=m["mastery"],cross=m["cross"],late=m["late"],steady=m["steady"],
              training=teach,independent=general,passed=teach*general)


if __name__=="__main__":
    for i in range(1,4):print(i,c.seal(audit(i,make(i))))
