"""HOURMARK. Separate switched evidence, binary quiet decisions, and delivered reads."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pendulum_counts as base
from pendulum_counts import ARMS,FIELDS,EXAMS,TIMES,STD,pin,rows
from report import output

BINS=("correct","unwanted","refused","wrong_job","wrong_link","read_loss")
SOURCE="hourmark"


def classify(expected,got,full):
    assert expected in range(4) and got in range(4)
    if expected==got:
        assert full or expected>=2
        return "correct" if full else "read_loss"
    assert not full
    if expected==1:return "unwanted"
    if got==1:return "refused"
    return "wrong_link" if min(expected,got)>=2 else "wrong_job"


def margins(z):
    """At integer threshold t, wait iff signal >= t. Strict gaps in millionths."""
    a,b,c,d=z
    assert all(isinstance(x,int) and 0<=x<=10**6 for x in z)
    lo,hi=max(a,c),min(b,d)
    fixed=(b-a,d-c)
    exchange=(b-c,d-a)
    return dict(lower=lo,upper=hi,gap=hi-lo,
            stronger=int(min(fixed)>0),reversed=int(max(fixed)<0),
            authority=int(min(exchange)>0),wrong_source=int(max(exchange)<0),
            new_last=int(b>a),new_first=int(d>c),
            separated=int(hi>lo),unresolved=int(hi==lo),backwards=int(max(b,d)<min(a,c)))


def threshold(records):
    # An interval contributes iff lower < t <= upper. Include saturated endpoints.
    events=defaultdict(int)
    for x in records:
        a,b=x["lower"],x["upper"]
        if a<b:
            events[a+1]+=1
            events[b+1]-=1
    best=current=0
    for t in sorted(events):
        current+=events[t]
        best=max(best,current)
    assert current==0
    return best


def quartet(i,j,arm,p,clock,index,items):
    assert len(items)==4
    y=[e[1]for e in items]
    assert y[0]in (0,2,3)and y==[y[0],1,y[0],1]
    assert len(set(row["bank"]for row,*_ in items))==1
    scores=[]
    counts=dict.fromkeys(BINS,0)
    binary=[]
    for row,goal,where,marker,depth in items:
        reads={k:row[arm+"_"+k]for k in FIELDS}
        scores.append(reads["silent"])
        full=base.score(reads,goal,where,marker,depth)["complete"]
        counts[classify(goal,reads["selected"],full)]+=1
        binary.append(int((goal==1)==(reads["selected"]==1)))
    stuck=int(sum(counts[k]for k in BINS[-3:])>0)
    return dict(seed=i,arm=arm,panel=p,clock=clock,j=j,family=j%8,q=index,task=y[0],
                source=pin([r["request"]for r,*_ in items]),observed=int(all(binary)),
                solved=int(counts["correct"]==4),active_error=stuck,**margins(scores),**counts)


def total(group):
    tags=("stronger","reversed","authority","wrong_source","new_last","new_first",
          "separated","unresolved","backwards","observed","solved","active_error",*BINS)
    z={k:sum(r[k]for r in group)for k in tags}
    assert sum(z[k]for k in BINS)==4*len(group)
    return dict(n=len(group),retrospective=threshold(group),max_ordered=z["separated"]+z["unresolved"],**z)


def contrast(a,b):
    assert len(a)==len(b)==96
    assert [(r["j"],r["q"],r["task"])for r in a]==[(r["j"],r["q"],r["task"])for r in b]
    out={}
    for key in ("separated","observed","solved","active_error"):
        out[key+"_new"]=sum(x[key]<y[key]for x,y in zip(a,b,strict=True))
        out[key+"_lost"]=sum(x[key]>y[key]for x,y in zip(a,b,strict=True))
    return out


def extract(i,decisions):
    by=defaultdict(dict)
    for r in decisions:
        if r["kind"]!="decision":continue
        j,p,k,c=(r[tag]for tag in ("j","panel","k","clock"))
        t,y,pos,_=base.cases.block(i,j,p)[k]
        assert (pin(t),y)==(r["request"],r["goal"]) and k not in by[j,p,c]
        by[j,p,c][k]=(r,y,pos,base.label(t,y),base.target(i,j,y)[1])
    grouped={}
    assert len(by)==288
    for p in EXAMS:
        for c in (TIMES if p in EXAMS[:2] else (STD,)):
            for arm in ARMS:
                items=[]
                for j in range(24):
                    entries=by[j,p,c]
                    assert sorted(entries)==list(range(16))
                    for q in range(4):
                        items.append(quartet(i,j,arm,p,c,q,[entries[4*q+m]for m in range(4)]))
                grouped[arm,p,c]=items
    return grouped


def summarize(i,grouped,controls):
    result={"rows":[],"summary":[],"families":[],"changes":[]}
    for (arm,p,c),items in grouped.items():
        fields=dict(seed=i,arm=arm,panel=p,clock=c)
        result["rows"].extend(items)
        aggregate=total(items)
        q=controls[arm,p,c]
        assert (q["paired"],q["complete"],q["unwanted"],q["refused"])==tuple(aggregate[k]for k in
                                      ("solved","correct","unwanted","refused"))
        result["summary"].append(dict(**fields,**aggregate))
        for f in range(8):
            family=[r for r in items if r["family"]==f]
            assert len(family)==12
            result["families"].append(dict(**fields,family=f,**total(family)))
        if c==STD and p==EXAMS[0]:continue
        prev=EXAMS[EXAMS.index(p)-1]if c==STD else p
        comparison=contrast(grouped[arm,prev,STD],items)
        result["changes"].append(dict(**fields,previous=prev,**comparison))
    return result


def run(mode):
    assert not sys.flags.optimize and mode in ("report","verify")
    base.verify()
    data=defaultdict(list)
    for source in rows("runs","pendulum"):
        i=source["seed"]
        block=[r for r in rows("tests","pendulum")if r["seed"]==i]
        assert source["tests"]==pin(block)
        controls={(r["arm"],r["panel"],r["clock"]):r for r in rows("summary","pendulum")if r["seed"]==i}
        result=summarize(i,extract(i,block),controls)
        for k,v in result.items():data[k].extend(v)
    assert data
    for k,v in data.items():
        if mode=="report":
            for idx in range(0,len(v),1008):
                output(f"{SOURCE}_{k}_{idx//1008+1:03d}.csv",v[idx:idx+1008])
        assert list(rows(k,SOURCE))==v
    for r in data["summary"]:
        if r["arm"]in ("clock","turn")and r["clock"]==STD:
            print("HOURMARK",*[r[k]for k in ("seed","panel","arm","solved","observed","separated",
                        "retrospective","backwards","unresolved","active_error")])


if __name__=="__main__":run(sys.argv[1])
