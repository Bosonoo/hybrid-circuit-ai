"""CROSSTIE. Exact scoring from public decision margins. No new fit or executable threshold."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from overrule_cases import directions,NEW,ARMS,pin,manifest
from loom_counts import rows,buckets
from farshore_counts import change
from statistics import median

SCALE=10**9
EPS=1000


def contrast(values,k):
    # All margins stored in billionths of a nat. The tolerance is one thousand units.
    assert len(values)==3 and all(len(a)==4 for a in values)
    desired=k%2+2
    def best(v):return max(range(4),key=v.__getitem__)
    def score(v):return round((max(v[0],v[2],v[3])-v[1])*SCALE)
    pos,a,b=values
    p,s,t=map(score,values)
    x,y,z=map(best,values)
    rest=max(pos[j]for j in (0,2,3)if j!=desired)
    d=round((pos[desired]-rest)*SCALE)
    chosen=int(x==desired and pos[desired]>max(rest,pos[1])+1.e-6)
    return dict(x=x,y=y,z=z,positive=p,swap=s,other=t,nonquiet=d,choice=chosen,
                actual=chosen*int(y==1 and z==1),both=int(y==1 and z==1),
                coupled=int(p-s>2*EPS),letter=int(p-t>2*EPS),
                possible=int(d>EPS and p-max(s,t)>2*EPS),distance=p-max(s,t))


def simultaneous(group):
    edges=[]
    for v in group:
        if not v["possible"]:continue
        start=max(v["swap"],v["other"])+EPS
        end=v["positive"]-EPS
        assert start<end
        edges.extend(((start,1),(end,-1)))
    best=current=0
    for _,step in sorted(edges):
        # End points first. Intervals are open and touching is insufficient.
        current+=step
        assert current>=0
        best=max(current,best)
    assert current==0
    return best


def panel(data):
    return dict(n=len(data),**{k:sum(v[k]for v in data)for k in
               ("choice","both","actual","coupled","letter","possible")},
               approvals=sum((v["y"]!=1)+(v["z"]!=1)for v in data),
               role=sum(v["nonquiet"]>EPS for v in data),
               centre=round(median(v["distance"]for v in data)),common=simultaneous(data))


def total(runs,items):
    assert runs and len(runs)==len(set(r["seed"]for r in runs))
    seedset={v["seed"]for v in runs}
    known={(r["seed"],r["arm"],r["deck"]):r for r in rows("options","overrule")}
    seen={(r["seed"],r["arm"]):r for r in rows("runs","overrule")}
    raw={(r["seed"],r["arm"],r["deck"],r["depth"],r["test"],r["j"]):r
          for r in rows("negative","overrule")if r["seed"]in seedset and r["arm"]in ARMS}
    trial=buckets(items,"seed","deck","arm","cut")
    assert len(items)==len(runs)*2*4*2*768
    table=[];styles=[];tallies=[];gates=[]
    for r in runs:
        i=r["seed"]
        assert r["deck"]==manifest()and pin([v for v in items if v["seed"]==i])==r["items"]
        for name in NEW:
            scores={}
            for a in ARMS:
                assert r["prior"]==seen[i,a]["exam"]
                for cut in (0,1):
                    vs=trial[i,name,a,cut]
                    assert len(vs)==len({(v["depth"],v["test"],v["j"])for v in vs})==768
                    assert [(v["depth"],v["test"],v["j"])for v in vs]==[
                        (d,k,j)for d in (4,6)for k in range(4)for j in range(96)]
                    for v in vs:
                        d,k,j=v["depth"],v["test"],v["j"]
                        match=raw[i,a,name,d,k,j]
                        assert v["question"]==match["question"]==pin(directions(name,d)[j][k])
                        if not cut:assert (v["x"],v["y"],v["z"])==(match["positive"],match["swapped"],match["changed"])
                        assert v["possible"]==int(v["distance"]>2*EPS and v["nonquiet"]>EPS)
                    tag=dict(seed=i,arm=a,deck=name,cut=cut)
                    scores[a,cut]=z=panel(vs)
                    if not cut:
                        prev=known[i,a,name]
                        assert z["actual"]==prev["intent"]and z["approvals"]==prev["approvals"]
                    table.append(dict(**tag,**z))
                    for u in range(4):
                        seq=[v for v in vs if v["wording"]==u]
                        assert len(seq)==192
                        styles.append(dict(**tag,wording=u,**panel(seq)))
                for k in ("actual","possible","choice","coupled","letter"):
                    plus,minus=change(*([v[k]for v in trial[i,name,a,b]]for b in (0,1)))
                    tallies.append(dict(seed=i,arm=a,deck=name,metric=k,repair=plus,spoil=minus))
            e=scores["echo",0]
            p=e["possible"]
            added=p-scores["echo",1]["possible"]
            vs=p-scores["clock",0]["possible"]
            gates.append(dict(seed=i,deck=name,actual=e["actual"],individual=p,common=e["common"],
                         extra_cut=added,extra_clock=vs,advantage=int(min(added,vs)>=96),
                         bias=int(p>=640>e["common"]),signal=int(p<640)))
    return dict(summary=table,styles=styles,changes=tallies,gates=gates)


def verify():
    t=total(list(rows("runs","crosstie")),list(rows("items","crosstie")))
    for k,v in t.items():assert list(rows(k,"crosstie"))==v,k
    for v in t["gates"]:print("CROSSTIE",*v.values())


if __name__=="__main__":verify()
