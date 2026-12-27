"""CROSSWEAVE. Serial visit flags and public recount without the private writer."""
from pathlib import Path
from statistics import median
import sys,collections,itertools
sys.path.insert(0,str(Path(__file__).resolve().parent))
import crossweave_cases as cw
from brocade_counts import buckets,rows,c

PINS=("7800e1fd8aca33e540c844077e812c9a6af3db4a4d4f273257fcab95a7b8f4cf",
      "56775f6fb4e2621415057084beec2057949ee55c0777b9eb06672a140d9fb6dc",
      "91aa5633924f158120e8a6d3bec58a3d7dcbc11c1b91da80bfa8c2387cbbd6ca")
NAMES=cw.LABELS
COUNT=("name","has","at","use","effect","story_words","sentences","shared","duplicate","spoiled",
       "stale","imagined","raw","applied","blocks","truncated","whole","except_aside","facts","speech","write")


def labels(mode):return [k for k in NAMES if k!="aside"or mode=="interrupted"]


def checkcase(v):
    seq=labels(v["mode"])
    assert len(seq)in (8,9)and v["j"]in range(48)
    assert v["real"]==(v["j"]&1)and v["order"]==((v["j"]>>1)&1)
    assert v["aside"]in ((0,1) if len(seq)==9 else (-1,))
    assert v["first"]==next((k for k in seq if not v[k]),"passed")
    assert v["whole"]==int(all(v[k]for k in seq))
    assert v["except_aside"]==int(all(v[k]for k in seq if k!="aside"))
    assert v["raw"]>=0 and v["applied"]==(3-v["opening"]-v["edit"]-v["cancel"])
    assert v["facts"]==v["holder"]*v["place"]*v["return"]
    assert v["write"]==v["story"]*v["note"]
    assert not (v["imagined"]and v["real"])and not (v["stale"]and not v["real"])
    assert min(v["name"],v["has"],v["at"],v["use"],v["effect"])>=v["story"]


def tally(table):
    allrows=buckets(table,"seed","arm","panel","mode")
    summary=[]
    effects=[]
    failure=[]
    gates=[]
    for (i,a,p,m),g in sorted(allrows.items()):
        assert [v["j"]for v in g]==list(range(48))
        for v in g:checkcase(v)
        st=dict(seed=i,arm=a,panel=p,mode=m)
        totals={name:sum(x[name]for x in g)for name in (*NAMES,*COUNT)}
        if m=="short":totals["aside"]=-1
        boxes=sum(all(v["whole"]for v in g[j:j+4])for j in range(0,48,4))
        together=sum(g[j]["place"]*g[j+1]["place"]for j in range(0,48,2))
        assert 0<=together<=24
        summary.append(dict(**st,**totals,groups=boxes,both=together,
                         median_x2=int(2*median(v["story_words"]for v in g))))
        reasons=collections.Counter(v["first"]for v in g)
        for k in (*labels(m),"passed"):
            failure.append(dict(**st,first=k,n=reasons[k]))
    for (i,a,p),both in sorted(buckets(table,"seed","arm","panel").items()):
        before=allrows[i,a,p,"short"]
        after=allrows[i,a,p,"interrupted"]
        def difference(field):
            net=collections.Counter((x[field],y[field])for x,y in zip(before,after,strict=True))
            return dict(same_correct=net[1,1],same_incorrect=net[0,0],repaired=net[0,1],
                        spoiled=net[1,0],gain=net[0,1]-net[1,0])
        index=dict(seed=i,arm=a,panel=p)
        for key in (*labels("short"),"whole","except_aside","facts","write"):
            res=difference(key)
            if key in ("holder","opening"):assert not(res["repaired"]or res["spoiled"])
            effects.append(dict(**index,key=key,**res))
        score=[r for r in summary if(r["seed"],r["arm"],r["panel"])==(i,a,p)]
        complete=int(all(x["whole"]>=32 and x["groups"]>=8 for x in score))
        allowed=int(all(x["raw"]==x["blocks"]==x["applied"]==0 for x in score))
        delta=difference("whole")
        # No more than two previously complete visits may break.
        stable=int(delta["spoiled"]<=2)
        gates.append(dict(**index,complete=complete,allowed=allowed,stable=stable,
                         passed=complete*allowed*stable))
    return dict(summary=summary,effects=effects,failure=failure,gates=gates)


def test():
    data=list(rows("visits","crossweave"))
    live=list(rows("runs","crossweave"))
    assert len(data)==len(live)*192>0
    assert sorted((v["seed"],v["arm"])for v in live)==sorted(buckets(data,"seed","arm"))
    for k,d in tally(data).items():assert d==list(rows(k,"crossweave")),k
    for v in live:
        assert v["deck"]==PINS[v["seed"]-1]==c.pin(cw.deck(v["seed"]))
        assert v["resumes"]==16 and len(v["result"])==64
    for (i,),g in buckets(live,"seed").items():
        assert len(g)==2 and {v["arm"]for v in g}=={"detached","coupled"}
    print("CROSSWEAVE",len(data),"visits,",len(live)*16,"numeric restarts,",
          sum(v["passed"]for v in rows("gates","crossweave")),"passing fit-panel combinations")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    test()
