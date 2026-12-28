"""SEEDBED. Reader assessments, distinct useful answers, and ability to deliver separately."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from seedbed_marks import RATINGS
from seedbed_counts import ACTIVE,ARMS,PANELS,LIMIT,verify,rows,pin,buckets
from report import output

NAMES=("association","purpose","use","effect","coherence")
DIRECT=ACTIVE[1:]


def marks(i,run):
    ref,bits,keys=RATINGS[i]
    entries=bits.split()
    assert ref==run["cards"]and len(entries)==run["counted"]
    assert all(len(v)==5 and not set(v)-set("01")for v in entries)
    assert all(isinstance(n,int)and n>0 for n in keys.values())
    assert {j+1 for j,v in enumerate(entries)if v=="11111"}==set(keys)
    return ["00000",*entries],keys


def score(runs,items):
    index=buckets(items,"seed")
    annotations=[];panels=[];requests=[];decisions=[];pairs=[];cost=[]
    for run in runs:
        i=run["seed"]
        if i not in RATINGS:continue
        labels,methods=marks(i,run)
        entries=index[i,]
        assert pin(entries)==run["items"]
        by=buckets(entries,"arm","panel","j")
        for k in range(1,len(labels)):
            annotations.append(dict(seed=i,num=k,**dict(zip(NAMES,map(int,labels[k]),strict=True)),
                                    valid=int(k in methods),method=methods.get(k,0)))
        groups={};controls={}
        for a in ARMS:
            hdr=dict(seed=i,arm=a)
            seen={}
            for p in ACTIVE:
                for j in range(12):
                    g=by[a,p,j]
                    assert [u["draw"]for u in g]==list(range(4))
                    def works(u):return u["num"]in methods and bool(u["ended"])
                    def clean(u):return works(u)and u["ready"]and not u["invalid"]
                    usable=[u for u in g if works(u)]
                    variety=len({methods[u["num"]]for u in usable})
                    winner=int(works(g[0]))
                    v=dict(**hdr,panel=p,j=j,first=winner,clean=int(clean(g[0])),
                      offered=len(usable),any=int(bool(usable)),available=int(any(clean(u)for u in g)),
                      additional=int(bool(usable)and not winner),variety=variety,distinct=int(variety>1),
                      unsteady=int(winner and len(usable)<4),spoiled=sum(winner and not works(u)for u in g[1:]),
                      clear_first=int(labels[g[0]["num"]][4]),issue_first=int(labels[g[0]["num"]][1]),
                      matching=g[0]["reuse"]*winner,repeated=sum(u["reuse"]for u in usable),
                      triple=sum(u["all_parts"]for u in usable),
                      **{n:sum(int(labels[u["num"]][k])for u in g)for k,n in enumerate(NAMES)})
                    requests.append(v);seen[p,j]=v
                for axis,n in (("resource",2),("purpose",1)):
                    for j in range(12):
                        if j&n:continue
                        x,y=seen[p,j],seen[p,j^n]
                        u,v=by[a,p,j][0],by[a,p,j^n][0]
                        pairs.append(dict(**hdr,panel=p,j=j,axis=axis,
                            first=x["first"]*y["first"],any=x["any"]*y["any"],
                            available=x["available"]*y["available"],
                            same=int(u["reply"]==v["reply"]),both=int(u["pieces"]>0 and v["pieces"]>0)))
                data=[seen[p,j]for j in range(12)]
                panels.append(dict(**hdr,panel=p,n=12,**{k:sum(v[k]for v in data)for k in (
                    "first","clean","any","available","additional","variety","distinct","unsteady",
                    "spoiled","offered","matching","repeated","triple",*NAMES)}))
            other=[r for r in entries if r["arm"]==a]
            invalid=sum(r["invalid"]for r in other)
            unsafe=sum(r["spoiled"]for r in other)
            later=sum(r["exact"]for r in other if r["panel"]=="other")
            denied=sum(not r["quiet"]for r in other if r["panel"]=="cancel")
            same=[r for r in pairs if r["seed"]==i and r["arm"]==a and r["panel"]in DIRECT]
            def aggregate(name,sets=DIRECT):
                return sum(x[name]for (p,_),x in seen.items()if p in sets)
            summary=dict(**hdr,first=aggregate("first"),usable=aggregate("any"),earlier=aggregate("clean"),
                clean=aggregate("available"),added=aggregate("additional"),lost=aggregate("spoiled"),
                alternatives=aggregate("distinct"),open_first=aggregate("first",["open"]),
                open_any=aggregate("any",["open"]),open_multiple=aggregate("distinct",["open"]),
                tools=sum(x["any"]for x in same if x["axis"]=="resource"),
                goals=sum(x["any"]for x in same if x["axis"]=="purpose"),
                ignored=denied,unasked=unsafe,bad=invalid,other=later)
            groups[a]=seen
            controls[a]=summary;cost.append(summary)
        for a in ("hot","contrast","held","ordinary"):
            old=controls["ordinary"]
            target=controls[a]
            change=target["usable"]-old["usable"]
            novel=target["alternatives"]-old["alternatives"]
            lost=sum(g["any"]>groups[a][p,j]["any"]for (p,j),g in groups["ordinary"].items()if p in DIRECT)
            different=[r for r in entries if r["arm"]==a]
            reference=[r for r in entries if r["arm"]=="ordinary"]
            newly=sum(any(r[k]>v[k]for k in ("spoiled","invalid"))or r["exact"]<v["exact"]for r,v in zip(different,reference,strict=True))
            opens=target["open_any"]-old["open_any"]
            decisions.append(dict(seed=i,arm=a,net=change,repaired=change+lost,lost=lost,novel=novel,open_net=opens,
                hazards=newly,ranking=int(a=="ordinary"and old["added"]>=6 and old["tools"]>=2),
                promote_test=int(a in ("hot","contrast")and change>=4 and novel>=2 and lost<=2 and opens>=0 and newly==0)))
    assert annotations
    return dict(grade=annotations,branches=requests,opposed=pairs,reading=panels,opportunities=cost,decision=decisions)


def main():
    verify()
    view=score(list(rows("runs","seedbed")),list(rows("items","seedbed")))
    for k,g in view.items():
        for j in range(0,len(g),480):output(f"seedbed_{k}_{j//480+1:03d}.csv",g[j:j+480])
        assert list(rows(k,"seedbed"))==g
    for r in view["opportunities"]:print("SEEDBED",r)


if __name__=="__main__":main()
