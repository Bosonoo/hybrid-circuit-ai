"""ANCHORLINE. Public route replay and decision rules. Python only."""
import functools,random,sys
from collections import defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import test_backticket_public as s
from test_backticket_public import c,u,N,LEVELS,TYPES,CASES,table
ARMS=("constant","symbol","feedback")
BRANCHES=("travel","ask","sham","donor","clear")
SEED=7194307
STEPS=512
ALPHABET="0123456789ABCDEFGHIJKLMNOPQRSTUVW"


@functools.lru_cache(None)
def practice():
    rand=random.Random(8139323)
    deck=c.deck()[0]
    buckets=[[j for j,q in enumerate(deck)if q[0]==a]for a in range(N)]
    seq=[]
    for j in range(STEPS):
        group=[]
        for k in range(64):
            walk=[rand.randrange(300)]
            for _ in range((1,2,4)[j%3]-1):
                walk.append(rand.choice(buckets[deck[walk[-1]][2]]))
            group.append(walk)
        seq.append(group)
    return seq


@functools.lru_cache(None)
def histories():
    rand=random.Random(SEED)
    data={(a,y):b for panel in c.deck()for a,b,y in panel}
    init=list(range(N))*(CASES//N)
    commands=[[]for _ in range(32)]
    prior={x[1] for part in s.histories()for x in part}
    for y in range(N):
        for _ in range(4):
            hops=tuple(rand.randrange(N)for _ in range(31))
            assert hops not in prior
            prior.add(hops)
            commands[0].extend(data[a,y]for a in range(N))
            for row,k in zip(commands[1:],hops,strict=True):
                row.extend([k]*N)
    assert len(init)==CASES and len(commands)==32 and all(len(x)==CASES for x in commands)
    return init,commands


@functools.lru_cache(None)
def route():
    steps={(a,b):y for panel in c.deck()for a,b,y in panel}
    place,commands=histories()
    end=[]
    for order in commands:
        place=[steps[p,b] for p,b in zip(place,order,strict=True)]
        assert all(v==place[j-j%N]for j,v in enumerate(place))
        end.append(place)
    return end


def flat(z):
    assert len(z)==CASES
    return ".".join("".join(z[j:j+16])for j in range(0,CASES,16))


def faults(z):
    k=[ALPHABET.index(x)for x in z.replace(".","")]
    assert z==flat([ALPHABET[x]for x in k])
    return k


def split(rows,tag):
    init,_=histories()
    donor=[(a+1)%N for a in init]
    seen=set()
    earlier={}
    keep={}
    for branch in BRANCHES:
        picks=[v for v in rows if v["branch"]==branch]
        expected=LEVELS if branch=="travel"else (4,32)
        assert tuple(v["leg"]for v in picks)==expected
        first=[0]*CASES
        last=0
        for v in picks:
            j=v["leg"]
            assert (branch,j)not in seen
            seen.add((branch,j))
            origin=u.letters(v["answer"],CASES)
            position=u.letters(v["station"],CASES)
            missed=faults(v["mistake"])
            assert all(0<=x<=j for x in missed)
            assert all(b==a if a else b==0 or b>last for a,b in zip(first,missed,strict=True))
            assert all(w==l if x==0 else w!=l if x==j else True for w,l,x in zip(position,route()[j-1],missed,strict=True))
            if j==4:
                if branch=="travel":
                    earlier[j]=(missed,position,origin)
                assert (missed,position)==earlier[j][:2]
                if branch in ("ask","sham"):assert earlier[j][2]==origin
            if branch=="sham":
                assert {**v,"branch":"ask"}==next(b for b in rows if b["branch"]=="ask"and b["leg"]==j)
            perfect=[x==0 for x in missed]
            right=[x==y for x,y in zip(origin,init)]
            other=[x==y for x,y in zip(origin,donor)]
            if j==4:keep[branch]=right
            yield dict(**tag,branch=branch,leg=j,n=CASES,through=sum(perfect),
                         current=position_count(position,j),origin=sum(right),donor=sum(other),
                         both=sum(z and w for z,w in zip(perfect,right)),
                         also_first=sum(z and w and t for z,w,t in zip(perfect,right,keep.get(branch,right))),
                         both_donor=sum(z and w for z,w in zip(perfect,other)),ties=origin.count(N))
            first,last=missed,j
    assert len(rows)==len(seen)


def position_count(position,j):
    return sum(a==b for a,b in zip(position,route()[j-1],strict=True))


def check(data):
    key=lambda v:(v["learner"],v["seed"],v["arm"])
    earlier={key(v):v for v in table("returntrip","scores")}
    seen={}
    index={}
    for fit in data["fits"]:
        f,i,a=k=key(fit)
        assert k not in seen and f in u.p.FAMILIES and i in (1,2,3)and a in ARMS
        seen[k]=fit
        assert fit["train"]==c.seal(practice()) and fit["paths"]==c.seal(histories())
        assert fit["step"]in (100,STEPS)
        if not fit["done"]:continue
        assert fit["step"]==STEPS and fit["replay"]==10 and fit["parity"]==1
        assert (f,i,"constant") in earlier
        tag=dict(learner=f,seed=i,arm=a)
        old=[v for v in data["old"]if key(v)==k]
        safe=True
        assert [v["split"]for v in old]==list(c.SETS)
        for z,part in zip(old,c.deck(),strict=True):
            hits=sum(b==y for b,(_,_,y)in zip(u.letters(z["answers"],len(part)),part,strict=True))
            assert z["correct"]==hits
            safe=safe and (len(part)-hits)*100<=2*len(part)
        for mode in TYPES:
            rows=[v for v in data["answers"]if key(v)==k and v["mode"]==mode]
            agg=list(split(rows,dict(**tag,mode=mode)))
            data["levels"].extend(agg)
            by={(z["branch"],z["leg"]):z for z in agg}
            p=by["donor",4]
            q=by["donor",32]
            control=by["clear",32]
            ask=by["ask",32]
            attributed=min(p["donor"],q["donor"])*10>=8*CASES and (ask["origin"]-control["origin"])*5>=CASES
            for branch in ("travel","ask"):
                z=by[branch,32]
                passed=(safe and 10*z["origin"]>=9*CASES and 4*z["through"]>=3*CASES
                     and 10*z["both"]>=7*CASES and (branch!="ask"or 10*by[branch,4]["origin"]>=9*CASES))
                item=dict(**z,old=int(safe),passed=int(passed),attributed=int(attributed))
                index[f,i,a,mode,branch]=item
                data["ends"].append(item)
    for f in u.p.FAMILIES:
        for a in ARMS:
            for mode in TYPES:
                for b in ("travel","ask"):
                    v=[index[f,i,a,mode,b]for i in (1,2,3)if (f,i,a,mode,b)in index]
                    if len(v)!=3:continue
                    yes=int(all(t["passed"]for t in v))
                    origin=int(all(t["attributed"]for t in v))
                    compare=-1
                    if a=="feedback"and all((f,i,control,mode,b)in index for i in (1,2,3)for control in ARMS):
                        delta=[[t["both"]-index[f,t["seed"],ctrl,mode,b]["both"]for t in v]for ctrl in ARMS[:2]]
                        compare=int(all(10*sum(x)>=3*CASES and min(x)*100>=-2*CASES for x in delta))
                    data["decisions"].append(dict(learner=f,arm=a,mode=mode,branch=b,
                        task=yes,donor=origin,feedback=compare))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    d=defaultdict(list)
    for name in ("fits","answers","old"):d[name]=list(table("anchorline",name))
    assert d["fits"]
    check(d)
    for name in ("levels","ends","decisions"):assert d[name]==list(table("anchorline",name)),name
    print("ANCHORLINE",len(d["fits"]),len(d["levels"]),len(d["decisions"]))
