"""COLDOPEN. Recompute both halves and counterfactual pairs from anonymous fragment ratings."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from coldopen_marks import RATINGS
from loom_counts import buckets,rows
from playroom_trials import play,pin
PANELS=("direct","reword","other")
ARMS={"first":("compose","mixed","aligned","three","twelve"),
      "contrast":("entry","through"),"repeat":("last","full")}


def codes(bundle,i):
    _,ratings=RATINGS[bundle,i]
    assert all(len(y)==2 and y.isdigit()and 0<=int(y)<=25 for y in ratings.split())
    return (0,*map(int,ratings.split()))


def total(index,items):
    assert len(index)==len(RATINGS)>0
    trials=buckets(items,"bundle","seed")
    counts=[]
    types=[]
    changes=[]
    assert trials.keys()=={(r["bundle"],r["seed"])for r in index}==RATINGS.keys()
    for run in index:
        b,i=run["bundle"],run["seed"]
        cards=codes(b,i)
        assert RATINGS[b,i][0]==run["deck"]and pin(cards)==run["marks"]
        pool=trials[b,i]
        assert run["items"]==pin(pool)and run["n"]==len(pool)==len(ARMS[b])*72
        links={0:pin("")}
        seen={}
        for r in pool:
            for c,t in (("start","head"),("continuation","tail")):
                assert 0<=r[c]<len(cards)
                assert links.setdefault(r[c],r[t])==r[t]
                assert seen.setdefault(r[t],r[c])==r[c]
            assert r["present"]==int(bool(r["start"]))and r["long"]==int(bool(r["continuation"]))
            assert r["present"]>=r["long"]and r["prior"]>=r["complete"]and r["prior"]<=r["purpose"]
        assert len(links)==len(cards)==run["unique"]+1
        assert run["shown"]==sum(r["present"]+r["long"]for r in pool)
        assert run["copies"]==run["shown"]-run["unique"]
        groups=buckets(pool,"arm","panel")
        assert len(groups)==3*len(ARMS[b])
        for arm in ARMS[b]:
            reference=None
            for panel in PANELS:
                block=groups[arm,panel]
                assert [r["j"]for r in block]==list(range(24))
                judgments=[]
                tests=play(panel)
                for j,r in enumerate(block):
                    q=tests[j]
                    assert r["request"]==pin(q)
                    y=1+4*q["pair"]+q["goal"]
                    assert r["aim"]==y!=r["alternative"]==block[j^1]["aim"]
                    d=dict(seed=i,bundle=b,arm=arm,panel=panel,j=j)
                    for k,tag in (("start","before"),("continuation","after")):
                        choice=cards[r[k]]
                        d[tag]=int(choice==y)
                        d[tag+"_other"]=int(choice==r["alternative"])
                        d[tag+"_alien"]=int(0<choice<25 and choice not in (y,r["alternative"]))
                        d[tag+"_unclear"]=int(choice==0 and bool(r[k]))
                        d[tag+"_absent"]=int(not r[k])
                        d[tag+"_conflict"]=int(choice==25)
                        assert sum(v for f,v in d.items()if f.startswith(tag))==1
                    before,after=d["before"],d["after"]
                    d.update(both=before*after,new=after*(1-before),lost=before*(1-after),
                       passes=r["complete"],review=r["prior"],earlier=r["purpose"],
                       full=before*after*r["complete"],aligned=before*after*r["prior"],
                       mismatch=r["prior"]*(1-before),late=r["prior"]*after*(1-before),
                       unknown=r["prior"]*(1-before)*(1-after),absent=1-r["present"],
                       short=r["present"]-r["long"],entered=r["entered"],stop=r["ended"],
                       later=r["follow"],raw=int(r["raw"]!=0))
                    judgments.append(d)
                types.extend(judgments)
                data=dict(seed=i,bundle=b,arm=arm,panel=panel,n=24)
                for name in list(judgments[0])[5:]:data[name]=sum(r[name]for r in judgments)
                assert data["after"]-data["before"]==data["new"]-data["lost"]
                for name in ("before","after","both","passes","review","full","earlier"):
                    data["pair_"+name]=sum(judgments[j][name]*judgments[j^1][name]for j in range(0,24,2))
                data.update(same_start=0,same_end=0,different_end=0,different_start=0,
                          both_empty=0,empty_start=0,empty_end=0,late_pair=0,early_pair=0,one_late=0)
                for j in range(0,24,2):
                    c,d=block[j:j+2]
                    x,y=judgments[j:j+2]
                    opening=c["start"]==d["start"]!=0
                    end=c["continuation"]==d["continuation"]!=0
                    starts=bool(c["start"]and d["start"])
                    ends=bool(c["continuation"]and d["continuation"])
                    data["same_start"]+=opening
                    data["same_end"]+=end
                    data["different_end"]+=opening and ends and not end
                    data["different_start"]+=end and starts and not opening
                    data["both_empty"]+=not c["present"]and not d["present"]
                    data["empty_start"]+=not starts
                    data["empty_end"]+=not ends
                    data["late_pair"]+=opening*x["after"]*y["after"]
                    data["early_pair"]+=end*x["before"]*y["before"]
                    data["one_late"]+=opening and ends and not end and (x["after"]!=y["after"])
                data["candidate"]=int(data["different_end"]>=3 and data["after"]-data["before"]>=4)
                counts.append(data)
                if panel=="direct":reference=judgments
                if panel=="reword":
                    changed=dict(seed=i,bundle=b,arm=arm,n=24)
                    for k in ("before","after","both","passes","review","full","absent","raw"):
                        changed[k+"_gain"]=sum(v[k]>u[k]for u,v in zip(reference,judgments,strict=True))
                        changed[k+"_loss"]=sum(v[k]<u[k]for u,v in zip(reference,judgments,strict=True))
                    changes.append(changed)
    return dict(summary=counts,paired=changes,indicators=types)


def verify():
    data=total(*(list(rows(k,"coldopen"))for k in ("index","items")))
    for k,t in data.items():assert t==list(rows(k,"coldopen")),k
    for r in data["summary"]:
        if r["panel"]=="direct":
            print("COLDOPEN",*(r[k]for k in ("seed","arm","before","after","both","review","aligned",
                                              "pair_both","same_start","different_end","late_pair","candidate")))


if __name__=="__main__":verify()
