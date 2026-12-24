"""TENOR. Recount complete decisions without a saved model."""
from collections import defaultdict
import replyform_totals as first

ARMS=("joint","latent","taught","scrambled","gru")
LEVELS=("name","title","line","full")
CONTROL=("old","fixed")
RESERVED=("triple","four","transfer")


def tally(t,i):
    tests={}
    rows=[r for r in t["openings"]if r["seed"]==i]
    for test in RESERVED:
        for mode in ARMS:
            z=[x for x in rows if x["test"]==test and x["mode"]==mode]
            assert len(z)==256 and {x["j"]for x in z}==set(range(256))
            triple=test=="triple"
            sizes=LEVELS[:3]if triple else LEVELS
            for row in z:
                assert 0<row["to_name"]<row["to_title"]<row["to_line"]<row["length"]
                assert all(row[k]==-1 or 0<row[k]<row["length"]for k in sizes)
                if not triple:
                    assert row["restore_long"]==row["full"]and row["restore_short"]==row["name"]
                    assert row["to_full"]==-1
            good=lambda x:all(x[n]==x["to_"+n]for n in sizes)
            major=sum(good(x)for x in z)
            stats=dict(seed=i,test=test,mode=mode,
                **{n:sum(r[n]==r["to_"+n]for r in z)for n in LEVELS[:3]},complete=major,
                cut=-1 if triple else sum(x["full"]!=-1 for x in z),
                changed=-1 if triple else sum(x["restore_long"]!=x["name"]for x in z),
                useful=-1 if triple else sum(x["restore_long"]==-1 and x["restore_short"]==x["to_name"]for x in z),
                erased_short=-1 if triple else sum(x["off"]==x["to_name"]for x in z),
                erased_long=-1 if triple else sum(x["off"]==-1 for x in z),
                article=sum(x["article"]for x in z),correct_the=sum(good(x)and x["article"]for x in z),
                predictions=sum(sum(x["belief_"+n]==j for j,n in enumerate(sizes))for x in z))
            if test=="transfer":assert stats["article"]==128
            t["summary"].append(stats)
            tests[test,mode]=stats
    # Compare against the measured fixed response for each repeated
    # triple. The original unchanged proposal never cuts an opening.
    book=defaultdict(list)
    for r in rows:
        if r["test"]!="triple":continue
        book["openings"].append(r)
        if r["mode"]=="joint":
            book["openings"].append(dict(r,mode="old",name=-1,title=-1,line=-1))
            book["openings"].append(dict(r,mode="fixed",name=r["fixed"],title=r["fixed"],line=r["fixed"]))
    book["turns"]=[z for z in t["turns"]if z["seed"]==i]
    first.count(book,i,CONTROL+ARMS,"scrambled")
    for k in ("conditions","old","decision"):
        for z in book[k]:
            row=dict(z)
            name=z["mode"]
            if k=="decision":
                if name in ARMS:
                    assert row["whole"]==tests["triple",name]["complete"]
                    dev,blind=(tests[q,name]for q in ("four","transfer"))
                    delta=blind["complete"]-tests["transfer","joint"]["complete"]
                    allowed=all(x["complete"]>=192 and x["cut"]<=5 for x in (dev,blind))
                    row.update(early=dev["complete"],late=blind["complete"],advantage=delta,
                       eligible=int(allowed and row["passed"]),
                       attribution=int(allowed and row["passed"]and name=="latent"and delta>=32))
                else:row.update(early=-1,late=-1,advantage=0,eligible=0,attribution=0)
            t[k].append(row)
