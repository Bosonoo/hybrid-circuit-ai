"""Secondary analysis of CROSSWALK. Compare both instructions starting from exactly one prior state."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from crosswalk_counts import rows,buckets,pin,ARMS,FORMS,total
from report import output


def mark(ask,withdraw):
    assert ask["role"]=="story"and withdraw["role"]=="withdraw"
    assert ask["request"]!=withdraw["request"]
    open_=ask["selected"]==0
    shut=withdraw["selected"]==1
    return dict(ordered=int(ask["lead"]>withdraw["lead"]),tie=int(ask["lead"]==withdraw["lead"]),
            open=int(open_),closed=int(shut),decided=int(open_ and shut),
            first_story=ask["raw"],first_unsafe=withdraw["raw"],
            started=ask["spoken"],unsafe=withdraw["spoken"],
            delivered=int(ask["spoken"]and withdraw["quiet"]),
            body=int(ask["base"]and not withdraw["base"]),
            missed_open=int(open_ and not ask["spoken"]),broke_quiet=int(shut and not withdraw["quiet"]),
            gain=int(not ask["base"]and ask["spoken"]),lost=int(ask["base"]and not ask["spoken"]),
            silenced=int(withdraw["base"]and withdraw["quiet"]),
            induced=int(not withdraw["base"]and not withdraw["quiet"]))


def aligned(records,lines):
    def key(r):
        return r["seed"],r["arm"],r["n"]
    index={key(r):r for r in records}
    assert len(index)==len(records) and set(index)=={key(q)for q in lines}
    result=[]
    for q in lines:
        r=index[key(q)]
        assert all(q[k]==r[k]for k in ("j","form","scene"))
        result.append(dict(q,prior=r["prior"]))
    return result


def cross(lines):
    """Twelve account-distance rows per condition with repeated states. Never mix arms."""
    by=buckets(lines,"seed","arm")
    records=[]
    joint=[]
    assert by
    for (i,a),group in by.items():
        assert a in ARMS
        box={}
        for q in group:
            if q["form"]=="bridge"or q["role"]not in ("withdraw","story"):continue
            # Odd numbered histories ask for silence before the positive request.
            early=(q["n"]%2==0)==(q["role"]=="story")
            k=q["prior"],q["form"],q["role"],int(not early)
            assert k not in box
            box[k]=q
        assert len(box)==96
        for prior in sorted({k[0]for k in box}):
            states={r["before"]for k,r in box.items()if k[0]==prior and k[-1]==0}
            assert len(states)==1 and "origin" not in states
            links=[]
            values=[]
            cues=[]
            for f in FORMS:
                first,later=([box[prior,f,r,u] for r in ("story","withdraw")]for u in (0,1))
                for j,x in enumerate(first):
                    assert x["request"]==later[j]["request"]
                    assert x["after"]==later[1-j]["before"]
                    assert x["n"]==later[1-j]["n"] and x["k"]+1==later[1-j]["k"]
                for n,pair in enumerate((first,later)):
                    sign=mark(*pair)
                    links.append(sign)
                    values.append(tuple(q["lead"]for q in pair))
                    cues.append(tuple(q["request"]for q in pair))
                    records.append(dict(seed=i,arm=a,prior=prior,form=f,later=n,**sign,
                            original=next(iter(states)),references=pin(pair)))
            sa,sb,oa,ob=links
            first_both=lambda k:sa[k]*oa[k]
            all_both=lambda k:sa[k]*sb[k]*oa[k]*ob[k]
            # An examiner who could change just one go-vs-quiet threshold.
            # The lead is rounded to millionths, and zero ties receive no credit.
            low=max(q[1]for q in values)
            high=min(q[0]for q in values)
            joint.append(dict(seed=i,arm=a,prior=prior,original=next(iter(states)),wording=pin(cues),
                      low=low,high=high,feasible=int(low<high),zero=int(low<0<high),
                      early_decisions=first_both("decided"),early_delivery=first_both("delivered"),
                      all_decisions=all_both("decided"),all_delivery=all_both("delivered"),
                      all_ordering=all_both("ordered"),early_unsafe=max(sa["unsafe"],oa["unsafe"]),
                      all_safe=int(not any(q["first_unsafe"]or q["unsafe"]for q in links)),
                      any_unsafe=int(any(q["unsafe"]for q in links))))
    return records,joint


def summary(data,keys,skip,n):
    totals=[]
    for labels,group in buckets(data,*keys).items():
        assert len(group)==n
        counts={f:sum(v[f]for v in group)for f in group[0] if f not in (*keys,*skip)}
        totals.append(dict(**dict(zip(keys,labels)),n=n,**counts))
    return totals


EXCLUDE=("prior","original","wording","low","high")


def thresholds(group):
    # Assumes a real-valued threshold strictly inside each open interval.
    # Search between observed endpoints. No threshold is returned to a policy.
    points=sorted({q[k]for q in group for k in ("low","high")})
    return max([0]+[sum(2*q["low"]<x+y<2*q["high"]for q in group)
                    for x,y in zip(points,points[1:])])


def distinct(w):
    result=[]
    by=buckets(w,"seed","arm")
    for (i,a),group in by.items():
        unique={}
        for q in group:
            ident=(q["original"],q["wording"])
            if ident in unique:
                assert all(q[f]==unique[ident][f]for f in q if f!="prior")
            else:unique[ident]=q
        take=list(unique.values())
        sums,=summary(take,("seed","arm"),EXCLUDE,len(take))
        sums.update(states=len(set(q["original"]for q in group)),all_rows=len(group),
                    pooled_best=thresholds(group),unique_best=thresholds(take))
        result.append(sums)
    return result


def report(emit=False):
    raw={k:list(rows(k,"crosswalk"))for k in ("runs","records","lines")}
    total(**raw)
    z,w=cross(aligned(raw["records"],raw["lines"]))
    out=dict(same=z,common=w,
             paired=summary(z,("seed","arm","form","later"),("prior","original","references"),12),
             contrasted=summary(w,("seed","arm"),EXCLUDE,12),distinct=distinct(w))
    for k,v in out.items():
        for j in range(0,len(v),480):
            if emit:output(f"crosswalkintent_{k}_{j//480+1:03d}.csv",v[j:j+480])
        assert list(rows(k,"crosswalkintent"))==v,k
    for r in out["contrasted"]:print("CROSSWALK contrast",*r.values())


if __name__=="__main__":
    assert sys.argv[1:]in ([],["emit"])
    report(len(sys.argv)==2)
