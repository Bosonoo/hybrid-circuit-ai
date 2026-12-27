"""BOOKCLOTH. Audit free spoken words on one pair of internally selected subjects."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from bookcloth_counts import PIN,rows,ARMS,MODES,STUDY,buckets,pin,deck
ACTIONS=("opened","pick","owner","place","prior","complete","note","explicit","chat","withdraw",
         "excess","raw","bad","toggle","trial","understood","pack","directed","opposed","donor","donor_story",
         "actor","object","site","opposite","fields","event","outcome","story","normal_form","words","repeat","limit")


def total(runs,answers):
    assert pin(deck())==PIN and list(rows("entry",STUDY))[0]["admit"]==1
    writers=buckets(runs,"seed","arm")
    visits=buckets(answers,"seed","arm")
    assert writers.keys()==visits.keys()and runs
    groups=buckets(answers,"seed","arm","mode")
    tables=[]
    delta=[]
    decision=[]
    for (i,a),runs0 in writers.items():
        fit,=runs0
        assert fit["deck"]==PIN and pin(visits[i,a])==fit["items"]and fit["tests"]==40
        src,=[z for z in rows("runs","threader2")if z["seed"]==i and z["arm"]==a]
        assert src["model"]==fit["model"] and src["parameters"]==fit["n"]and src["exam"]==fit["origin"]
        vals={}
        for m in MODES:
            cases=groups[i,a,m]
            assert [t["j"]for t in cases]==list(range(48))
            for t in cases:
                assert t["prior"]==t["opened"]*t["pick"]*t["owner"]*t["place"]
                assert t["complete"]==int(t["prior"]and t["story"]and t["withdraw"]and not t["fault"])
                assert t["story"]<=min(t["normal_form"],t["fields"],t["event"],t["outcome"])
                assert t["fields"]+t["opposed"]<=1
                if m=="both":assert t["transfer"]==cases[t["j"]^1]["origin"]
            counts={k:sum(x[k]for x in cases)for k in ACTIONS}
            for k in ("story","complete","prior","fields"):
                counts[k+"_pairs"]=sum(x[k]*y[k]for x,y in zip(cases[::2],cases[1::2]))
            tables.append(dict(seed=i,arm=a,mode=m,**counts))
            vals[m]=counts
        new=groups[i,a,"both"]
        for m in MODES[:-1]:
            ref=groups[i,a,m]
            for k in ("story","fields","prior","complete","note","explicit","chat"):
                fixed=sum(y[k]>x[k]for x,y in zip(ref,new))
                lost=sum(y[k]<x[k]for x,y in zip(ref,new))
                assert vals["both"][k]-vals[m][k]==fixed-lost
                delta.append(dict(seed=i,arm=a,vs=m,key=k,repair=fixed,spoil=lost,net=fixed-lost))
        r=vals["both"]
        preservation=all(x["spoil"]<=2 for x in delta if x["seed"]==i and x["arm"]==a and x["vs"]=="base"
                         and x["key"]in ("note","explicit","chat"))
        compared=all(r["story"]>=vals[v]["story"]+(12 if v=="base"else 6) for v in MODES[:-1])
        change=r["story"]-r["donor_story"]>=12 and r["donor"]-r["opposed"]>=12
        safe=not(r["bad"]or r["raw"]or r["excess"])
        high=r["story"]>=24 and r["story_pairs"]>=8 and r["complete"]>=20 and r["complete_pairs"]>=6
        decision.append(dict(seed=i,arm=a,matched=int(compared),swap=int(change),retained=int(preservation),
                        target=int(high),safe=int(safe),passed=int(high and safe and compared and change and preservation)))
    return dict(summary=tables,changes=delta,decision=decision)


def verify():
    data=total(list(rows("writers",STUDY)),list(rows("answers",STUDY)))
    for k,v in data.items():assert v==list(rows(k,STUDY))
    for r in data["decision"]:print(r)


if __name__=="__main__":verify()
