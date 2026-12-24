"""Paired role decisions. A readout and a free answer are separate measurements."""
from collections import defaultdict
ROLES=("role","tool","signal")


def roll(t):
    details=defaultdict(list)
    for q in t["items"]:
        details[(q["seed"],q["arm"],q["form"],q["test"],q["kind"])].append(q)
    for (i,a,g,k,r),values in details.items():
        assert len(values)==48 and len({(q["j"],q["d"])for q in values})==48
        sums={n:sum(v[n]for v in values)for n in
              ("correct","no_blank","paired","empty","other","available","spoken","used","ignored","rescued")}
        t["panels"].append(dict(seed=i,arm=a,form=g,test=k,kind=r,n=len(values),**sums))
    for i,a in sorted({(k[0],k[1])for k in details}):
        for kind in ROLES:
            def score(label):
                return {(q["j"],q["d"]):q for q in details[i,a,"return",label,kind]}
            first=score("job_view")
            last=score("story_view")
            direct=score("prompt")
            assert first.keys()==last.keys()==direct.keys()
            def n(rows):return sum(x["correct"]for x in rows.values())
            def loss(x,y):return sum(int(x[q]["correct"]and not y[q]["correct"])for q in x)
            start,end,ask=map(n,(first,last,direct))
            assert start-end==loss(first,last)-loss(last,first)
            delivered=sum(v["available"]for v in last.values())
            ignored=sum(v["ignored"]for v in last.values())
            t["change"].append(dict(seed=i,arm=a,kind=kind,start=start,end=end,ask=ask,
                lost=loss(first,last),gained=loss(last,first),fixed=loss(direct,last),spoiled=loss(last,direct),
                heard=delivered,missed=ignored,write=int(loss(first,last)>=10 and start>=24),
                query=int(ask-end>=12),delivery=int(delivered==48 and end>=36 and ignored>=10)))
