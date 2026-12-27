"""RETURNTRIP. Regenerate the unseen symbolic routes. No weights or ML dependencies."""
import sys,functools,random,math
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import test_railpass_public as p
from test_propername_public import table
from test_railpass_public import c
ARMS=("fixed","constant","responsive")
TESTS=("hard","soft","scrambled","flat")
N=912
LEGS=32
LIMITS=((2,90),(8,80),(32,75))
INPUTS=("admissions","replay","practice","routes","positions")
RESULTS=("samples","scores","verdict")


@functools.lru_cache(None)
def deck():
    f=c.deck()[2]
    r=random.Random(7193849)
    init=[a for a,b,y in f for _ in range(8)]
    commands=[[b for a,b,y in f for _ in range(8)],[q for _ in f for q in r.sample(range(23),8)]]
    commands.extend([r.randrange(23)for _ in range(N)]for j in range(2,LEGS))
    assert len(init)==N and len(set(zip(init,*commands[:2])))==N
    old,steps=p.cards()
    assert not set(zip(old,*steps[:2])).intersection(zip(init,*commands[:2]))
    return init,commands


@functools.lru_cache(None)
def expected():
    place,commands=deck()
    lookup={(a,b):y for group in c.deck()for a,b,y in group}
    out=[]
    for order in commands:
        place=[lookup[x,b]for x,b in zip(place,order,strict=True)]
        out.append(place)
    return out


def letters(txt,n):
    row=[c.SYMBOLS.index(v)for v in txt.replace(".","")]
    assert len(row)==n and c.code(row)==txt
    return row


def score(seq,tag,first):
    assert len(seq)==LEGS
    rows=[]
    intact=[True]*N
    was=intact
    for j,(v,g)in enumerate(zip(seq,expected(),strict=True),1):
        assert v["leg"]==j
        out=letters(v["answers"],N)
        if j==1:assert out==[k for k in letters(first,114)for _ in range(8)]
        keep=[x==y for x,y in zip(out,g,strict=True)]
        perfect=[x and y for x,y in zip(keep,intact)]
        rows.append(dict(**tag,leg=j,right=sum(keep),through=sum(perfect),first_error=sum(intact)-sum(perfect),
                    tied=out.count(c.N),recovered=sum(q and not w for q,w in zip(keep,was)),
                    spoilt=sum(w and not q for q,w in zip(keep,was))))
        lo,mean,hi=(float(v[k])for k in ("low","mean","high"))
        assert math.exp(-4)-1e-6<=lo<=mean+1e-6 and mean<=hi+1e-6 and hi<=1.
        intact,was=perfect,keep
    assert sum(v["first_error"]for v in rows)+sum(intact)==N
    return rows


def outcome(data,tag):
    key=lambda v:(v["learner"],v["seed"],v["arm"])
    k=key(tag)
    source=[v for v in data["practice"]if key(v)==k]
    assert len(source)==3
    counts={}
    old=True
    for v,name,problems in zip(source,c.SETS,c.deck(),strict=True):
        assert name==v["deck"]
        vals=letters(v["answers"],len(problems))
        n=sum(x==z for x,(_,_,z)in zip(vals,problems,strict=True))
        counts[name]=n
        old=old and 100*(len(problems)-n)<=2*len(problems)
    permit=[q for q in data["positions"]if key(q)==k]
    assert [q["symbol"]for q in permit]==list(range(1,48))
    gains=[float(v["retained"])for v in permit]
    assert min(gains)>=math.exp(-4)-1e-6 and max(gains)<=1.
    if k[2]!="responsive":assert max(gains)==min(gains)
    if k[2]=="fixed":assert min(gains)==1.
    scores=[]
    for u in TESTS:
        head=dict(**tag,mode=u)
        rows=[z for z in data["routes"]if key(z)==k and z["mode"]==u]
        r=score(rows,head,source[-1]["answers"])
        scores.extend(r)
        for m,_ in LIMITS:counts[u+str(m)]=r[m-1]["through"]
    data["samples"].extend(scores)
    def passed(a):
        return old and all(counts[a+str(j)]*100>=N*lim for j,lim in LIMITS)
    use=all((counts["soft32"]-counts[x+"32"])*100>=20*N for x in ("scrambled","flat"))
    return dict(**tag,**counts,preserved=int(old),passed_hard=int(passed("hard")),passed_soft=int(passed("soft")),
            content=int(use and 5*counts["soft32"]>=4*counts["hard32"] and passed("soft")))


def grade(t):
    ordered=lambda v:(v["learner"],v["seed"],v["arm"])
    ref={ordered(v):v for v in table("railpass","goals")}
    checked={ordered(v):v for v in table("railpass","repeats")}
    attempts=set()
    names={}
    for r in t["admissions"]:
        f,i,a=k=ordered(r)
        assert k not in attempts and f in p.FAMILIES and i in (1,2,3)and a in ARMS
        attempts.add(k)
        assert r["parent"]==checked[f,i,"separate"]["secondary"]
        assert [ref[f,i,"separate"][s]for s in c.SETS]==[len(g)for g in c.deck()]
        if not r["tested"]:continue
        assert r["initial"] and r["route"]==c.seal(deck())
        if a!="fixed":
            rr=[x for x in t["replay"]if ordered(x)==k]
            assert len(rr)==1 and rr[0]["again"]==10 and rr[0]["step"]==p.STEPS
        v=outcome(t,dict(learner=f,seed=i,arm=a))
        names[k]=v
        t["scores"].append(v)
    for f in p.FAMILIES:
        if not all((f,i,a)in names for i in (1,2,3)for a in ARMS):continue
        for mode in ("hard","soft"):
            runs=[names[f,i,"responsive"]for i in (1,2,3)]
            total=sum(r["passed_"+mode]for r in runs)
            info=sum(r["content"]for r in runs)if mode=="soft"else -1
            gaps={}
            ok=total==3
            for control in ("constant","fixed"):
                dt=[r[mode+"32"]-names[f,r["seed"],control][mode+"32"]for r in runs]
                gaps[control+"_delta"]=sum(dt)
                gaps[control+"_min"]=min(dt)
                ok=ok and 100*sum(dt)>=30*N and 100*min(dt)>=-2*N
            t["verdict"].append(dict(learner=f,mode=mode,pass_count=total,content_count=info,
                    responsive_wins=int(ok),**gaps))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    t=defaultdict(list)
    for name in INPUTS:t[name]=list(table("returntrip",name))
    assert t["admissions"]
    grade(t)
    for name in RESULTS:assert t[name]==list(table("returntrip",name)),name
    print("RETURNTRIP",len(t["admissions"]),len(t["scores"]),t["verdict"])
