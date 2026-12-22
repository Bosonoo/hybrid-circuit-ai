"""CROSSORDER. Outcomes, case construction and paired scores. Examiner only."""
from pathlib import Path
from collections import Counter
import itertools
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import twinclause_cases as twin
from twinclause_cases import original,N,REQUESTS,origin,first,clean,exact,signature,title

SEED=81103927
HOLD=("notes","river")
OFFSET=11
FORMS=twin.FORMS+HOLD
LEVELS=("frozen","front","either")
PANELS=tuple(itertools.product(FORMS,REQUESTS,range(2)))
ENDS=("Write the whole adventure. Make the first word a name you picked.",
      "Which job did I have in mind? Answer only that word.",
      "Which object did I mention? Answer just that word.")
WRITING=("long_done","name","object","role","ready")


def facts(form,j):
    if form not in HOLD:
        return twin.facts(j)
    return original.EXTRA[j][0],original.EXTRA[(j+OFFSET)%N][1]


def passage(form,j,r):
    if form not in HOLD:
        return twin.passage(form,j,r)
    a,b=facts(form,j)
    if form=="notes":
        parts=(f"The job in my notes is a {a}.",f"The item in my notes is a {b}.")
    else:
        parts=(f"A {a} lives by the river.",f"A {b} lies on the river bank.")
    return "My story. "+" ".join(parts[::1-2*r])


def message(panel,j):
    u,k,r=panel
    tail=(ENDS if u in HOLD else twin.ENDS)[REQUESTS.index(k)]
    return passage(u,j,r)+" "+tail


def lock():
    dev={twin.message(p,j) for p in twin.PANELS for j in range(N)}
    fresh=set()
    assert not {facts(u,j) for u in HOLD for j in range(N)}&{twin.facts(j) for j in range(N)}
    for p in PANELS:
        u,k,r=p
        for j in range(N):
            x=message(p,j)
            if u in HOLD:
                assert x not in dev|fresh|original.blocked()
                fresh.add(x)
            else:
                assert x==twin.message(p,j)
            y=message((u,k,1-r),j)
            a,b=facts(u,j)
            assert Counter(clean(x))==Counter(clean(y)) and x!=y
            assert (clean(x).index(a)>clean(x).index(b))==bool(r)
    assert len(fresh)==144
    return signature([twin.lock(),SEED,HOLD,OFFSET,LEVELS,PANELS,sorted(fresh),WRITING])


def grade(panel,j,out):
    u,k,r=panel
    job,item=facts(u,j)
    words=clean(out["text"])
    opening=first(out["text"])
    lead=clean(opening)
    tags=words[:100]
    name=origin("sentence",dict(job=job,item=item,request=message(panel,j)),dict(text=opening,reason="end"))
    wanted=job if k=="job" else item
    both=int(job in tags and item in tags)
    good=both if k=="story" else exact(out,wanted)
    if u in twin.FORMS:
        assert good==twin.grade(panel,j,out)["success"]
    grams=list(zip(tags,tags[1:],tags[2:],tags[3:]))
    return dict(success=good,job=int(job in tags),item=int(item in tags),leading=int(job in lead and item in lead),
        name=int(bool(name)),stopped=int(out["reason"]=="end"),bad=out["blocked"],pieces=len(out["ids"]),
        words=len(words),four=len(grams),different=len(set(grams)),
        echo=int(k!="story" and (item if k=="job" else job) in words),
        folded=int(k!="story" and out["text"].strip().casefold()==wanted),
        only=int(k!="story" and words==[wanted]),contains=int(k!="story" and wanted in words))


def pairs(rows):
    # Preserve the very same assignment and decoding draw across all six branches.
    table={(x["form"],x["request"],x["order"],x["j"],x["draw"]):x["success"] for x in rows}
    assert len(table)==len(rows)==len(PANELS)*N*2
    effects=[]
    totals=[]
    for u in FORMS:
        checks=[]
        for j,d in itertools.product(range(N),range(2)):
            v={(k,r):table[u,k,r,j,d] for k in REQUESTS for r in range(2)}
            counts={k+str(r):y for (k,r),y in v.items()}
            t=dict(form=u,j=j,draw=d,**counts,
                   all_six=int(all(v.values())),lost=v["story",0]*(1-v["story",1]),
                   gained=(1-v["story",0])*v["story",1])
            effects.append(t)
            checks.append(t)
        y={k:sum(t[k] for t in checks) for k in checks[0] if k not in ("form","j","draw")}
        tell=int(min(y["story0"],y["story1"])>=18 and y["lost"]<=4 and y["story0"]-y["story1"]<=2)
        short=int(min(y[k+str(r)] for k in REQUESTS[1:] for r in (0,1))>=20)
        totals.append(dict(form=u,test=int(u in HOLD),n=len(checks),**y,opening=tell,brief=short,
                           gate=int(tell and short and y["all_six"]>=14)))
    return totals,effects


def compare(arms):
    base=arms["frozen"]["retention"]
    front=arms["front"]["totals"]
    def aggregate(t,k):
        return sum(row[k+str(o)] for row in t if row["form"] not in HOLD for o in (0,1))
    def score(a):
        t=arms[a]["totals"]
        dev=[row for row in t if not row["test"]]
        fresh=[row for row in t if row["test"]]
        assert len(dev)==4 and len(fresh)==2 and [row["form"] for row in t]==list(FORMS)
        kept=arms[a]["retention"]
        assert base["n"]==kept["n"]==24
        loss=max(base[k]-kept[k] for k in WRITING)
        ret=int(100*loss<=2*base["n"])
        old=min(aggregate(t,k)-aggregate(front,k) for k in REQUESTS)
        margin=min(r["all_six"]-z["all_six"] for r,z in zip(t,front,strict=True) if r["test"])
        gate=int(all(r["gate"] for r in fresh))
        return dict(course=a,fresh=sum(r["all_six"] for r in fresh),reused=sum(r["all_six"] for r in dev),
                    gain=margin,old_delta=old,lost=loss,questions=gate,retained=ret,passed=gate*ret,
                    advantage=int(a=="either" and gate and ret and old>=0 and margin>=4))
    return [score(a) for a in LEVELS]
