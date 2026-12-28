"""Recount the LEITMOTIF comparisons using only synthetic course metadata and public receipts."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows,buckets
from leitmotif import PANELS,pin,samples,play
from dresscircle_counts import BITS,FAMILY
KEYS=("issue","result","ordered","action","line","original","substitute","adapted","unrelated",
      "twin_ordered","twin_action","own_full","own_cast","own_assigned","own_only",
      "next_full","next_cast","next_assigned","next_only","follow","silent","literal","complete")


def earlier(name):
    return {(v["seed"],v["arm"],v["panel"],v["j"]):v for v in rows("judgments",name)if v["family"]=="study"}


def total(runs,cases):
    receipts={(r["seed"],r["arm"],r["cycle"],r["panel"],r["j"]):r for r in rows("visits","repertory")}
    marks={(r["seed"],r["arm"],r["cycle"],r["panel"],r["j"]):r for r in rows("items","dresscircle")}
    a1=earlier("longkeel")
    a4=earlier("repertoryfinal")if any(r["cycle"]==4 for r in runs)else {}
    data=buckets(cases,"seed","arm","cycle")
    assert len(data)==len(runs)==len(set((r["seed"],r["arm"],r["cycle"])for r in runs))
    results=[];twins=[]
    for r in runs:
        i,a,b=r["seed"],r["arm"],r["cycle"]
        pack=data[i,a,b]
        assert pin(samples(i))==r["own"]and pin(samples(i%3+1))==r["other"]
        assert pin(pack)==r["cases"]and len(pack)==72
        assert r["exam"]==next(x["exam"]for x in rows("runs","repertory")
                             if (x["seed"],x["arm"],x["cycle"])==(i,a,b))
        for p in PANELS:
            block=[x for x in pack if x["panel"]==p]
            assert len(block)==24
            for j,(q,x)in enumerate(zip(play(p),block,strict=True)):
                z=receipts[i,a,b,p,j]
                u=(a1[i,FAMILY[a],p,j]if b==1 else a4[i,a,p,j]if b==4 else marks[i,a,b,p,j])
                assert x["j"]==j and pin(q)==x["prompt"]==z["prompt"]
                assert x["known"]==int(p!="other"or j%2==0)
                assert all(x[k]==z[k]for k in ("follow","literal","eligible"))
                assert all(x[k]==u[k]for k in BITS)
                assert x["complete"]==int(all(x[k]for k in BITS)and x["eligible"])
                assert x["line"]<=x["action"]<=x["ordered"]<=min(x["issue"],x["result"])
                if x["clean"]==block[j^1]["clean"]:assert x["twin_ordered"]==block[j^1]["ordered"]
                assert x["own_only"]==x["own_assigned"]*(1-x["own_cast"])
                assert x["next_only"]==x["next_assigned"]*(1-x["next_cast"])
                assert x["known"]or not x["original"]
            tag=dict(seed=i,arm=a,cycle=b,panel=p)
            for condition in (("all","familiar","held")if p=="other"else ("all",)):
                matched=[x for x in block if condition=="all"or (condition=="familiar")==bool(x["known"])]
                for test in ("any","passed","failed"):
                    group=[x for x in matched if test=="any"or (test=="passed")==bool(x["complete"])]
                    metrics={k:sum(v[k]for v in group)for k in KEYS}
                    results.append(dict(**tag,condition=condition,test=test,n=len(group),
                         distinct=len({v["clean"]for v in group if not v["silent"]}),**metrics))
            pairs=list(zip(block[::2],block[1::2],strict=True))
            def whole(f):return sum(int(f(x)and f(y))for x,y in pairs)
            twins.append(dict(**tag,n=len(pairs),duplicate=sum(x["clean"]==y["clean"]for x,y in pairs),
                     same_spoken=sum(bool(x["size"]and x["clean"]==y["clean"])for x,y in pairs),
                     opposite=whole(lambda q:q["ordered"]and not q["twin_ordered"]),
                     actions=whole(lambda q:q["action"]and not q["twin_ordered"]),
                     complete=whole(lambda q:q["complete"]),both=whole(lambda q:q["complete"]and q["action"]),
                     follow=whole(lambda q:q["follow"])))
    return dict(summary=results,pairs=twins)


def verify():
    data=total(*(list(rows(k,"leitmotif"))for k in ("runs","cases")))
    for k,v in data.items():assert list(rows(k,"leitmotif"))==v,k
    for x in data["summary"]:
        if x["test"]=="passed"and x["condition"]in ("held","all"):
            print("LEITMOTIF",*[x[k]for k in ("seed","cycle","arm","panel","condition","n","ordered","action",
                  "substitute","adapted","own_cast","own_only","next_assigned")])


if __name__=="__main__":verify()
