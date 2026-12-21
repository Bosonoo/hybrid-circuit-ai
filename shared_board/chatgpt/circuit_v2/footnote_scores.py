"""FOOTNOTE. Join three visits from one writer using public records only.

No private data, model, transcript, camera frame or labels are provided to any
policy. The forecasts are separately evaluated spellings. They are not actions.
"""
from collections import defaultdict
from pathlib import Path
import csv

ROOT=Path(__file__).resolve().parent/"metrics"
SIZE={"held":24,"length":12,"five":12}
PARTS=("direct","own","changed")
REPORT=("start","direct","interrupt","correct","following","unsafe","silent","stuck",
        "chat","effect","repair","before_correct","offered_correct","spoiled")


def number(row,k,default=-1):
    return int(row[k]) if row and row.get(k,"")!="" else default


def allone(row,keys):
    return all(number(row,k)==1 for k in keys.split())


def evaluate(row,motor,exam):
    """A direct, B after mention elsewhere, C after change to this story."""
    def route(part):
        return number(motor.get(part),"first")
    def value(part,via):
        step=exam.get((part,via))
        if step:
            assert int(step["route"])==route(part)
            if int(step["exact"]):
                assert int(step["stop"])
        return number(step,"exact")
    raw=[value(k,"immediate") for k in PARTS]
    after=[value(k,"own") for k in PARTS]
    the_file=[route(k) for k in ("own","exchange","blank")]
    if "own" in motor:
        assert the_file.count(the_file[0])==3
    a,b,c=map(route,PARTS)
    context=allone(row,"aside change start")
    prior=allone(row,"direct") and a==0 and number(row,"look_direct")==0
    later=allone(row,"interrupt following") and b==3
    revision=allone(row,"correct") and c==0 and number(row,"look_correction")==0
    certain=allone(row,"chat silent quiet_checked") and not (
        number(row,"unsafe") or number(row,"stuck"))
    routes=(a,b,c)==(0,3,0)
    joint=prior and later and revision and context and certain
    assert not joint or routes
    if allone(row,"following"):
        assert allone(row,"start aside effect interrupt follow_swap paired empty_stop")
        assert number(row,"prefix")>0
        assert the_file==[3,3,3]
    measured=context and min(*raw,*after)>=0
    # Treat missing examiner branches as unproved, never as a miss that
    # qualifies a history for a selective win.
    need=measured and raw==[1,0,1] and after[1:]==[1,0]
    strict=joint and need
    minima=[float(exam[k,"immediate"]["least"]) if (k,"immediate") in exam else -1.
            for k in PARTS]
    assert all(x==-1 or 0<=x<=1.000001 for x in minima)
    dip=min(minima)>=0 and minima[1]<min(minima[0],minima[2])
    loud=raw[1]==0 and minima[1]>.95
    # Hindsight controls are allowed the exact direct or offered spelling.
    # The fixed strategy uses the same destination in ALL three branches.
    # The stale one looks after either announcement, including real changes.
    fixed=measured and (raw==[1,1,1] or after==[1,1,1])
    stale=measured and raw[0]==after[1]==after[2]==1
    oracle=measured and all(max(x,y)==1 for x,y in zip(raw,after))
    # An additional, informed examiner can choose inspection by the kind
    # of announcement alone. This does not look at spelling confidence.
    cue_only=measured and raw[0]==after[1]==raw[2]==1
    assert not need or (oracle and not (fixed or stale))
    return dict(**{k:int(row[k]) for k in REPORT},
        routes=int(routes and context),complete_tests=int(measured),
        direct_A=raw[0],direct_B=raw[1],direct_C=raw[2],
        page_A=after[0],page_B=after[1],page_C=after[2],
        first_A=a,first_B=b,first_C=c,immediate_ok=int(prior),
        reread_ok=int(later),revision_ok=int(revision),guards_ok=int(certain),
        all_three=int(prior and later and revision and context),
        joint=int(joint),need=int(need),strict=int(strict),
        below_both=int(dip and measured),need_dip=int(dip and need),
        strict_dip=int(dip and strict),high_error=int(loud and measured),
        interrupted_error=int(measured and raw[1]==0),
        strict_high_error=int(loud and strict),fixed=int(fixed),
        stale=int(stale),oracle=int(oracle),cue_only=int(cue_only))


def summarize(rows):
    assert rows and len({r["case"] for r in rows})==len(rows)
    skip=("first_","direct_","page_")
    allowed=[k for k in rows[0] if k!="case" and not k.startswith(skip)]
    assert all(r[k] in (0,1) for r in rows for k in allowed)
    return dict(n=len(rows),**{k:sum(r[k] for r in rows) for k in allowed})


def grade(paper,other,previous):
    n=paper["n"]
    assert n in (12,24) and n==other["n"]
    margin=paper["strict"]-other["strict"]
    positive=int(paper["joint"]>=n//2 and paper["strict"]>=n//4)
    safe=int(not paper["unsafe"] and not paper["stuck"])
    return dict(joint=paper["joint"],strict=paper["strict"],shuffled=other["strict"],
                margin=margin,positive=positive,safe=safe,earlier=previous,
                passed=int(positive and safe and previous and margin>=n//6))


def read(p):
    with p.open(encoding="utf-8-sig",newline="") as stream:
        yield from csv.DictReader(stream)


def shards(folder,name):
    files=sorted(folder.glob(name+"_*.csv"))
    assert files==[folder/(name+"_%02d.csv"%i) for i in range(1,len(files)+1)]
    for f in files:
        yield from read(f)


def split(rows,keys):
    out=defaultdict(dict)
    for r in rows:
        if r.get("panel")=="old":
            continue
        label=(r["arm"],r["seed"],r["lesson"],r.get("relative","0"),r["panel"])
        item=tuple(r[k] for k in keys)
        assert item not in out[label],(label,item)
        out[label][item]=r
    return out

def measure(root=ROOT):
    results=defaultdict(list)
    totals={}
    previous={}
    for study in ("coda","codar"):
        def data(name):
            return read(root/(study+"_"+name+".csv"))
        def stream(name):
            return shards(root,study+"_"+name)
        v=split(stream("visits"),("case",))
        m=split(stream("motor"),("case","part"))
        q=split(stream("forecast"),("case","part","view"))
        group=split(data("totals"),())
        for r in data("decisions"):
            old="transfer_pass" if study=="coda" else "passed"
            previous[study,r["arm"],r["seed"]]=int(r[old])
        done=set()
        for r in data("restart"):
            ran=(r["arm"],r["seed"],r["lesson"],r.get("relative","0"))
            assert ran not in done and len(r["result"])==64
            done.add(ran)
            expected=("held","length") if study=="coda" else (
                ("five",) if ran[-1]=="0" else tuple(SIZE))
            assert all(len(v[ran+(k,)])==SIZE[k] for k in expected)
            assert sum(int((str(j),"own") in m[ran+(k,)])
                       for k in expected for j in range(SIZE[k]))==int(r["repeated"])
        for label,rows in sorted(v.items()):
            arm,seed,lesson,relative,panel=label
            if label[:-1] not in done:
                continue
            assert lesson in ("paper","shuffled")
            assert set(rows)=={(str(j),) for j in range(SIZE[panel])}
            meta=dict(source=study,arm=arm,seed=int(seed),relative=int(relative),
                      lesson=lesson,panel=panel)
            items=[]
            for j in range(SIZE[panel]):
                case=str(j)
                motor={k:y for (i,k),y in m[label].items() if i==case}
                exam={(k,f):y for (i,k,f),y in q[label].items() if i==case}
                assert "write" in motor
                r=rows[case,]
                mate=rows[str(j^1),]
                assert int(r["paired"])==int(mate["start"])
                entry=dict(case=j,**evaluate(r,motor,exam))
                items.append(entry)
                results["cases"].append(dict(**meta,**entry))
            summary=summarize(items)
            given=group[label][()]
            for k in ("n",*REPORT):
                assert summary[k]==int(given[k]),(label,k)
            assert summary["strict"]<=summary["joint"]<=summary["following"]
            results["totals"].append(dict(**meta,**summary))
            key=(arm,seed,relative,panel,lesson)
            assert key not in totals
            totals[key]=summary
    for (a,i,r,p,t),stats in sorted(totals.items()):
        if t!="paper" or (a,i,r,p,"shuffled") not in totals:
            continue
        source="codar" if r=="1" else "coda"
        if (source,a,i) not in previous:
            continue
        comp=totals[a,i,r,p,"shuffled"]
        d=grade(stats,comp,previous[source,a,i])
        results["decisions"].append(dict(arm=a,seed=int(i),relative=int(r),panel=p,**d))

    return results


def tables(root=ROOT):
    for name,rows in measure(root).items():
        for j in range(0,len(rows),850):
            yield "footnote_"+name+"_%02d.csv"%(1+j//850),rows[j:j+850]


def emit():
    import report
    for key,rows in tables():
        report.output(key,rows)
        print(key,len(rows))


def check(root=ROOT):
    n=0
    required=set()
    for key,rows in tables(root):
        required.add(key)
        assert list(read(root/key))==[{k:str(v) for k,v in r.items()} for r in rows]
        n+=len(rows)
    assert required=={p.name for p in root.glob("footnote_*.csv")} and n
    print("Verified",len(required),"public tables and",n,"rows")


if __name__=="__main__":
    check()
