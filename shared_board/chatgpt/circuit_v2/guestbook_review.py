"""GUESTBOOK. Assistant judgements from the blinded reading. All other visits count."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from guestbook_mask import order,select,verified,rows,buckets,pin,ARMS,SETS,PANELS
from guestbook_marks import read


def totals():
    writers,entries=select()
    stamp,judgements=read()
    tags=order(entries)
    assert len(tags)==len(judgements)
    rank={tag:i for i,tag in enumerate(tags)}
    items=[]
    for v in entries:
        k=rank[v["card"]]
        q=judgements[k]
        passed=int(all(t for u,t in q.items()if u!="reason"))
        items.append(dict(seed=v["seed"],arm=v["arm"],dataset=v["dataset"],panel=v["panel"],j=v["j"],
                        card=v["card"],blind=k+1,stamp=stamp,**q,automatic=v["auto"],complete=passed))
    decision=buckets(rows("decision","guestbook"),"seed","dataset")
    source=buckets(rows("gates","guestbook"),"seed")
    sample=buckets(items,"seed","arm","dataset","panel")
    summary=[]
    gates=[]
    for i in (1,2,3):
        possible=[]
        for a in ARMS:
            for d in SETS:
                for p in PANELS:
                    part=sample.get((i,a,d,p),[])
                    n=len(part)
                    success=sum(v["complete"]for v in part)
                    auto=sum(v["automatic"]for v in part)
                    if a=="settle"and p=="meaning":
                        t,=decision[i,d]
                        assert (n,auto)==(t["upper"],t["automatic"])
                        possible.append(success)
                    summary.append(dict(seed=i,arm=a,dataset=d,panel=p,trials=48,considered=n,complete=success,
                         auto=auto,automatic_only=sum(v["automatic"]>v["complete"]for v in part),
                         review_only=sum(v["automatic"]<v["complete"]for v in part)))
        assert len(possible)==4
        before,=source[i,]
        gates.append(dict(seed=i,total=sum(possible),minimum=min(possible),eligible=before["eligible"],
                          passed=int(before["eligible"]and min(possible)>=12)))
    return dict(items=items,summary=summary,gates=gates)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    result=totals()
    if len(sys.argv)==2:
        from report import output
        stamp,review=read()
        actual=verified(Path(sys.argv[1]))
        assert pin(actual)==stamp and len(review)==len(actual)
        for t,v in result.items():
            for j in range(0,len(v),384):output(f"guestbookread_{t}_{j//384+1:03d}.csv",v[j:j+384])
    for t,v in result.items():
        if v:assert v==list(rows(t,"guestbookread"))
    for z in result["gates"]:print(z)
