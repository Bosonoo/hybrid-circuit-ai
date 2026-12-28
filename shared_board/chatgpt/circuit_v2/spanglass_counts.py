"""SPANGLASS. Public negative controls and ceilings, no checkpoints required."""
from pathlib import Path
from hashlib import sha256
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pivot_counts import strict,exam,pin,rows,buckets,SHAPE
from report import output

ARMS=("full","store","choose","together")
EARLY=("early","late","new","recast")
CASES={"earlier":EARLY,"ordinal":("standard","flipped","bridge","reserved"),
       "revise":("after","same","switch")}


def groups(block,name):
    return sum(all(r[name]for r in sub)for sub in buckets(block,"panel","group").values())


def count(data,logs):
    by={r["seed"]:r for r in logs}
    items=buckets(data,"seed","arm")
    parents={(r["seed"],r["arm"]):r for r in rows("runs","fullspan")}
    proof=buckets((r for r in rows("items","fullspan")if r["arm"].endswith("_quick")),"seed","arm")
    base=buckets(rows("items","bascule"),"seed")
    summary=[];cross=[]
    assert len(by)==len(logs)>0 and len(items)==4*len(logs)
    for i in sorted(by):
        assert by[i]["items"]==pin([t for a in ARMS for t in items[i,a]])
        for a in ARMS:
            b=a+"_quick"
            segment=items[i,a]
            assert by[i][a]==parents[i,b]["exam"]
            for j,(q,t,ref)in enumerate(zip(segment,exam(),proof[i,b],strict=True)):
                assert q["index"]==j and q["case"]==ref["case"]==pin(t[2])
                assert (q["panel"],q["group"])==t[:2]
                assert q["actual"]==strict(ref)==q[a]
                assert q["goal"]==bool(t[3]) and 0<=q["cert"]<=q["possible"]<=q["goal"]
                if q["goal"]:
                    assert q["possible"]<=q["clear"]and q["hold"]<=q["all"]
                    assert all(q["possible"]>=q[z]for z in ("actual","axis","unit","side","flip",*ARMS))
                if a=="full":
                    anchor=base[i,][j]
                    assert anchor["weights"]==q["weights"]and anchor["normal"]==q["actual"]
                    assert anchor["bound"]==q["possible"]and anchor["witness"]==q["cert"]
            for panel,labels in {**{p:(p,)for p in SHAPE},**CASES}.items():
                selected=[r for r in segment if r["panel"]in labels]
                assert len(selected)==sum(SHAPE[p][0]*SHAPE[p][1]for p in labels)
                assert len({r["goal"]for r in selected})==1
                complete={"groups_"+k:groups(selected,k)for k in ("actual","cert","possible","unit","clear","hold","all")}
                counts={k:sum(r[k]for r in selected)for k in
                         ("goal","actual","cert","possible","unit","side","axis","flip","clear","hold","all")}
                failed=[r for r in selected if r["goal"]and not r["possible"]]
                reason=dict(below=sum(t["ceiling"]<50000000 for t in failed),
                   clear_only=sum(t["clear"]and not t["hold"]for t in failed),
                   keep_only=sum(t["hold"]and not t["clear"]for t in failed),
                   either=sum(t["clear"]and t["hold"]for t in failed),
                   neither=sum(not t["clear"]and not t["hold"]for t in failed),
                   still=sum(not t["all"]for t in failed))
                summary.append(dict(seed=i,arm=a,panel=panel,n=len(selected),
                    inaccessible=len(failed),**counts,**complete,**reason))
                for key in ARMS:
                    repaired=sum(q[key]>q["actual"]for q in selected)
                    lost=sum(q[key]<q["actual"]for q in selected)
                    new=sum(q[key]for q in selected)
                    assert new==counts["actual"]+repaired-lost
                    cross.append(dict(seed=i,storage=a,read=key,panel=panel,n=len(selected),
                        current=counts["actual"],changed=new,repaired=repaired,spoiled=lost,
                        before=complete["groups_actual"],after=groups(selected,key)))
    return dict(panels=summary,cross=cross)


def export(h):
    table=dict(runs=[],items=[])
    for i in (1,2,3):
        b=h/"v2spanglass28"
        if not (b/f"repeat{i}.json").exists():continue
        x,y=(json.loads((b/f"{k}{i}.json").read_bytes())for k in ("exam","repeat"))
        v=x["proof"]
        assert v==y["proof"]and v["seed"]==i and pin(v)==x["stamp"]==y["stamp"]
        assert all(sha256(Path(__file__).with_name(k+".py").read_bytes()).hexdigest()==s
                   for k,s in v["sources"].items())
        table["runs"].append(dict(seed=i,sources=pin(v["sources"]),items=pin(v["table"]),
               run=x["stamp"],first_ms=round(x["seconds"]*1000),reverse_ms=round(y["seconds"]*1000),
               **dict(zip(ARMS,v["parent"],strict=True))))
        table["items"].extend(v["table"])
    table.update(count(table["items"],table["runs"]))
    for k,t in table.items():
        for j in range(0,len(t),774):output(f"spanglass_{k}_{j//774+1:03d}.csv",t[j:j+774])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if len(sys.argv)>1:export(Path(sys.argv[1]))
    data=list(rows("items","spanglass"))
    result=count(data,list(rows("runs","spanglass")))
    for k,v in result.items():assert v==list(rows(k,"spanglass"))
    print("SPANGLASS checked",len(data),"items and",len(result["cross"]),"crosses")
