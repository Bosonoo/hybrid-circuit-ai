"""JACKET. Validate the crossing and score all interventions on the published outputs."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import frontporch_counts as ref
from frontporch_cases import pin,history,ORDER,PANELS,STYLES
from loom_counts import rows,buckets
STUDY="jacket"
ARMS=tuple("w"+format(x,"03b")for x in range(1,7))
ALL=("w000",*ARMS,"w111")
PARTS=("writer","relay","inlet")
CONTROLS={"original":"w000","linked":"w111"}


def contrast(i,after,before,x,y,field):
    assert len(x)==len(y)
    up=sum(a>b for a,b in zip(x,y))
    down=sum(a<b for a,b in zip(x,y))
    assert sum(x)-sum(y)==up-down
    return dict(seed=i,arm=after,control=before,kind=field,n=len(x),total=sum(x),prior=sum(y),gain=up-down,up=up,down=down)


def marks(group):
    trials=buckets(group,"style","j")
    assert len(trials)==96
    visits=[]
    for style in STYLES:
        for j in range(48):
            seq=trials[style,j]
            r=history(j,style)
            assert [q["name"]for q in seq]==list(ORDER[r["panel"]])
            for k,x in enumerate(seq):
                assert x["message"]==pin(r["lines"][k])and x["t"]==k
                assert x["ok"]==int(x["right"]and not x["blocked"])
                assert x["excess"]==int(x["name"]in ref.QUIET and not x["empty"])
                assert x["fresh"]==j//2%2
            visits.append(int(all(x["ok"]for x in seq)))
    def short(f):
        return [x["ok"]for x in group if x["name"]in ("holder","place")and f==x["fresh"]]
    def take(k):return [x["ok"]for x in group if x["name"]==k]
    results=dict(known=short(0),new=short(1),story=take("story"),chat=take("chat"),pick=take("pick"),
                 remember=take("holder"),where=take("place"),visit=visits,
                 pairs=[u*v for u,v in zip(visits[::2],visits[1::2])],
                 blocked=[x["blocked"]for x in group],excess=[x["excess"]for x in group])
    assert all(len(results[k])==96 for k in ("known","new","visit","remember","where","pick"))
    assert len(results["story"])==len(results["chat"])==24
    return results


def total(runs,items):
    run=buckets(runs,"seed","arm")
    controls=[dict(q,arm=CONTROLS[q["arm"]])for q in rows("items","frontporch")if q["arm"]in CONTROLS]
    by=buckets([*items,*controls],"seed","arm")
    sources={(q["seed"],CONTROLS[q["arm"]]):q for q in rows("runs","frontporch")if q["arm"]in CONTROLS}
    assert len(runs)==len(run)and len(by)==len(run)+6
    summary=[]
    effects=[]
    gates=[]
    compare=[]
    for i in sorted({q["seed"]for q in runs}):
        stamps=set()
        parts={}
        sets={}
        scores={}
        for a in ALL:
            group=by[i,a]
            if a in ARMS:
                r,=run[i,a]
                assert pin(group)==r["answers"]and r["n"]==52631190
                assert r["old"]==sources[i,"w000"]["model"]and r["new"]==sources[i,"w111"]["model"]
                assert r["deck"]==sources[i,"w000"]["deck"]and r["warm"]>0
                assert r["model"]not in (r["old"],r["new"])and r["model"]not in stamps
                stamps.add(r["model"])
                assert sum(r[k+"_n"]for k in PARTS)==4653009
                for k,label in enumerate(PARTS):
                    key=label,a[k+1]
                    parts.setdefault(key,r[label])
                    assert r[label]==parts[key] and r[label]==r[label+"_"+a[k+1]]
            mark=scores[a]=marks(group)
            sets[a]=group
            baseline=sets["w000"]
            assert all(r["message"]==q["message"]and r["spelling"]==q["spelling"]and
                       r["choice"]==q["choice"]and r["memory"]==q["memory"]and r["address"]==q["address"]
                       for r,q in zip(group,baseline,strict=True))
            assert all(q["blocked"]>=0 for q in group)
            summary.append(dict(seed=i,arm=a,**{k:sum(v)for k,v in mark.items()},
                      same=sum(v["spelling"]==w["spelling"]for v,w in zip(group,baseline,strict=True))))
        assert len(stamps)==len(ARMS)and len(set(parts.values()))==6
        for k,label in enumerate(PARTS,1):
            for a in ALL:
                if a[k]!="0":continue
                ctrl=a[:k]+"1"+a[k+1:]
                for metric in ("new","known","visit","pairs","story","chat","pick"):
                    effects.append(dict(section=label,**contrast(i,a,ctrl,scores[a][metric],scores[ctrl][metric],metric)))
        for a in ALL:
            for b in ("w000","w111"):
                if a==b:continue
                for k in ("new","known","visit","pairs","story","remember","where","chat","pick"):
                    compare.append(contrast(i,a,b,scores[a][k],scores[b][k],k))
        restore="w101"
        def vs(tag):return {q["kind"]:q for q in compare if q["seed"]==i and q["arm"]==tag and q["control"]=="w111"}
        r=vs(restore)
        writer=vs("w011")
        inlet=vs("w110")
        gain=r["new"]["gain"]
        margin=gain-max(writer["new"]["gain"],inlet["new"]["gain"])
        cost=max(r["story"]["down"],r["known"]["down"])
        visits=r["visit"]["gain"]
        safe=all(sum(scores[restore][k])<=sum(scores["w111"][k])for k in ("excess","blocked"))
        gates.append(dict(seed=i,arm=restore,gain=gain,writer=writer["new"]["gain"],inlet=inlet["new"]["gain"],
                margin=margin,visits=visits,loss=cost,story=r["story"]["down"],known=r["known"]["down"],
                safe=int(safe),passed=int(gain>=12 and margin>=8 and cost<=2 and visits>=4 and safe)))
    return dict(summary=summary,effects=effects,controls=compare,gates=gates)


def check():
    panels=total(list(rows("runs",STUDY)),list(rows("items",STUDY)))
    for k,v in panels.items():assert v==list(rows(k,STUDY)),k
    for r in panels["gates"]:print("JACKET",r)


if __name__=="__main__":check()
