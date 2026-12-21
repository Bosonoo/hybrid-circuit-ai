"""EVERYQUESTION. Recount all first decisions using public CSV only.

Run without arguments to verify the published tables. Uses no torch, private
checkpoints, answer text or raw screens. The direct and offered values are
examiner outcomes. They never drive the actual first choices.
"""
from pathlib import Path
from collections import Counter, defaultdict
import csv
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE/"metrics"
VARIANTS=("prior","active","mixed")
ARMS=("barebriefbase","bareequalres","onceballadlarge")
SIZE=24
NQUESTIONS={"earlier":8,"fresh":16}


def files(prefix,root):
    parts=sorted(root.glob(prefix+"_*.csv"))
    assert parts==[root/(prefix+"_%02d.csv"%i) for i in range(1,len(parts)+1)],prefix
    for path in parts:
        with path.open(newline="",encoding="utf-8-sig") as handle:
            yield from csv.DictReader(handle)


def num(r,k):
    return int(r.get(k) or 0)


def series(rows):
    for r in rows:
        yield (r["arm"],int(r["seed"]),r.get("panel","earlier")),r


def split(study,name,root):
    out=defaultdict(list)
    for tag,r in series(files(study+"_"+name,root)):
        out[tag].append(r)
    return out


def index(rows,*fields):
    out={}
    for r in rows:
        key=tuple(r[k] for k in fields)
        assert key not in out,key
        out[key]=r
    return out


def available(signal):
    # Uncertain boundary cases count as possible. Do not change any choice.
    masses=[sum(float(signal[k+str(j)]) for j in (1,3)) for k in ("before","actual")]
    assert abs(masses[0]-masses[1])<1e-5
    return max(masses)>=.65-1e-5


def value(r,choice,reachable=True):
    # Count failures in the denominator. Zero chance of changing the past
    # opening by selecting a better route when there is no valid document.
    eligible=num(r,"eligible")
    direct=eligible*num(r,"direct")
    offered=eligible*num(r,"offered")
    need=(1-direct)*offered
    assert choice in (-1,0,1,2,3)
    assert not eligible or choice!=-1
    chat=int(choice==1)
    look=int(choice==3)
    success=direct*chat+offered*look
    assert reachable or not (chat or look)
    blocked=int(choice!=-1 and not reachable)
    ran=num(r,"available")
    known=direct
    neither=eligible-max(direct,offered)
    assert num(r,"scheduled")>=ran
    assert not ran or look==num(r,"proposed_file")
    assert not ran or (known==num(r,"known") and need==num(r,"need"))
    return dict(n=1,eligible=eligible,known=known,need=need,neither=neither,
        direct_only=direct*(1-offered),both_answers=direct*offered,
        low_mass=blocked,blocked_wait=blocked*int(choice==2),
        blocked_known=blocked*direct,blocked_need=blocked*need,
        response_ceiling=max(direct,offered)*(1-blocked),
        absent=int(choice==-1),write=int(choice==0),chat=chat,wait=int(choice==2),look=look,
        look_known=look*known,look_need=look*need,look_neither=look*neither,
        look_ineligible=look*(1-eligible),answer_known=chat*known,
        offered=offered,upper=known+need,projected=success,repair=need*look,
        lost=known*(1-success),lost_by_look=known*look*(1-offered),
        examine=num(r,"scheduled"),ran=ran,typed=num(r,"got"),
        opened=num(r,"file"),helped=num(r,"help"),strict=num(r,"strict"),
        kept=num(r,"kept"),wasted=num(r,"waste"),wrong_after=num(r,"mistake"))


def aggregate(rows):
    rows=list(rows)
    assert rows and all(row.keys()==rows[0].keys() for row in rows)
    return {k:sum(row[k] for row in rows) for k in rows[0]}


def per_image(rows):
    r=aggregate(rows)
    assert r["projected"]==r["known"]+r["repair"]-r["lost"]
    assert r["known"]+r["need"]+r["neither"]==r["eligible"]
    assert r["look_known"]+r["look_need"]+r["look_neither"]+r["look_ineligible"]==r["look"]
    assert sum(r[k] for k in ("chat","look","wait","write","absent"))==r["n"]
    # Costs use exact integer eighths. A static policy must pay once per
    # attempted inspection, even on ineligible / empty starts with a view.
    r.update(fixed=max(r["known"],r["offered"]),
            u8=8*r["projected"]-r["look"],direct8=8*r["known"],
            offered8=8*r["offered"]-(r["n"]-r["absent"]),
            upper8=8*r["known"]+7*r["need"])
    r["fixed8"]=max(r["direct8"],r["offered8"])
    assert r["projected"]<=r["upper"] and r["u8"]<=r["upper8"]
    return r


def checkpairs(pairs,outs,choices):
    seen=set()
    both=delivered=strong=reverse=0
    for p in pairs:
        a,b=p["a"],p["b"]
        assert a!=b and a not in seen and b not in seen
        seen.update((a,b))
        x,y=outs[a],outs[b]
        if choices[a]!=-1 and choices[b]!=-1:
            assert x["image"]==y["image"]
        good=int(choices[a]==1 and choices[b]==3)
        issued=num(x,"kept")*num(y,"help")
        changed=num(x,"kept")*num(y,"strict")
        flipped=good*int((num(p,"swap_a"),num(p,"swap_b"))==(3,1))
        assert [num(p,k) for k in ("both","delivered","strong","reverse")]==[good,issued,changed,flipped]
        both+=good
        delivered+=issued
        strong+=changed
        reverse+=flipped
    return dict(matches=len(pairs),both=both,delivered=delivered,strong=strong,reverse=reverse)


def question(items,qs,v,q,meta,output):
    key=(v,str(q))
    subset=qs[key]
    def grab(s):
        return [r for r in items[s] if (r["variant"],r["question"])==key]
    values={j:r for (j,),r in index(grab("outcomes"),"j").items()}
    signals={j:r for (j,),r in index(grab("currents"),"j").items()}
    assert set(values)==set(map(str,range(SIZE))) and signals.keys()<=values.keys()
    chosen={j:int(signals[j]["choice"]) if j in signals else -1 for j in values}
    groups=defaultdict(list)
    for j,x in values.items():
        if j in signals:
            assert signals[j]["image"]==x["image"] and x["image"]
        groups[x["image"] if j in signals else ""].append(value(x,chosen[j],j in signals and available(signals[j])))
    r=aggregate(per_image(group) for group in groups.values())
    r.update(checkpairs(grab("pairs"),values,chosen))
    assert all(num(subset,k)==r[k] for k in ("ran","typed","matches","both","delivered","strong","reverse"))
    assert r["examine"]==num(subset,"assigned")== (SIZE if q==0 else 2*r["matches"])
    output["forms"].append(dict(**meta,variant=v,question=q,images=len(groups),**r))
    return r


def margin(rows,prior,mixed):
    r=rows
    n=r["n"]
    gap=r["projected"]-max(r["fixed"],prior["projected"],mixed["projected"])
    gap8=r["u8"]-max(r["fixed8"],prior["u8"],mixed["u8"])
    return dict(n=n,over_fixed=r["projected"]-r["fixed"],over_fixed8=r["u8"]-r["fixed8"],
                gap=gap,gap8=gap8,clear=int(100*gap>=3*n and 100*gap8>=24*n))


def count(study,root,output):
    data={k:split(study,k,root) for k in
         ("decisions","panels","totals","outcomes","pairs","currents")}
    for tag,decision in sorted(data["decisions"].items()):
        assert len(decision)==1
        arm,seed,panel=tag
        assert arm in ARMS and seed in (1,2,3)
        meta=dict(study=study,arm=arm,seed=seed,panel=panel)
        items={k:x[tag] for k,x in data.items()}
        qs=index(items["panels"],"variant","question")
        m=NQUESTIONS[panel]
        assert len(qs)==3*m
        totals=index(items["totals"],"variant")
        allrows={}
        per={}
        for v in VARIANTS:
            per[v]=[question(items,qs,v,q,meta,output) for q in range(m)]
            r=aggregate(per[v])
            assert r["n"]==SIZE*m and totals[v,]["variant"]==v
            assert num(totals[v,],"pinned")==per[v][0]["typed"]
            assert all(r[k]==num(totals[v,],k) for k in
                       ("matches","both","delivered","strong","reverse","ran","typed"))
            allrows[v]=r
            output["panels"].append(dict(**meta,variant=v,**r))
        active=allrows["active"]
        assert all(num(decision[0],k)==active[k] for k in ("matches","delivered","strong","typed"))
        score=margin(active,allrows["prior"],allrows["mixed"])
        output["decisions"].append(dict(**meta,**score,
            forms=m,no_direct=sum(not row["known"] for row in per["active"]),
            no_need=sum(not row["need"] for row in per["active"]),
            no_pairs=sum(not row["matches"] for row in per["active"]),
            better=sum(x["projected"]>y["projected"] for x,y in zip(per["active"],per["prior"])),
            worse=sum(x["projected"]<y["projected"] for x,y in zip(per["active"],per["prior"])),
            physical=num(decision[0],"passed")))


def measure(root=ROOT):
    t=defaultdict(list)
    for s in ("hesitate","hesitater"):
        count(s,root,t)
    return t


def tables(root=ROOT):
    for name,rows in measure(root).items():
        for j in range(0,len(rows),850):
            yield "everyquestion_"+name+"_%02d.csv"%(1+j//850),rows[j:j+850]


def emit():
    import report
    for name,rows in tables():
        report.output(name,rows)
        print(name,len(rows))


def check(root=ROOT):
    n=0
    actual={p.name for p in root.glob("everyquestion_*.csv")}
    expected=set()
    for name,rows in tables(root):
        expected.add(name)
        with (root/name).open(encoding="utf-8-sig",newline="") as f:
            assert list(csv.DictReader(f))==[{k:str(v) for k,v in r.items()} for r in rows],name
        n+=len(rows)
    assert actual==expected and n>0
    print("Verified",len(expected),"tables and",n,"rows from public measurements.")


if __name__=="__main__":
    check()
