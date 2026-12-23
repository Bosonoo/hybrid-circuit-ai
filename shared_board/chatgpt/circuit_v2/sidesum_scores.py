"""SIDESUM score production from stored records. Keep raw answers out of public output."""
from pathlib import Path
from collections import Counter,defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from sidesum_run import w,scripts,PANELS,SITE
from bookstand_cell import ACTORS


def emit():
    t=defaultdict(list)
    for i in (1,2,3):
        for a in ACTORS:
            root=Path("v2sidesum"+a+str(i))
            if not(report.DATA/root/"replay.json").exists():continue
            x,y=[report.read(root/(m+".json"))for m in ("exam","replay")]
            d=x["proof"]
            assert d==y["proof"]and d["files"]==scripts() and d["actor"]==a and d["seed"]==i
            origin=Path("v2bookstand"+a+str(i))/"restore.json"
            assert report.read(origin)["proof"]["policy"]==d["policy"]
            assert report.FILES[origin.as_posix()]==d["setup"]
            v=Path("v2heldvoice"+a+str(i))
            past=(report.DATA/v/"replay.json").exists()
            if past:receipt=report.read(v/"replay.json")["proof"]["groups"]
            key=dict(actor=a,seed=i)
            by=defaultdict(list)
            def observe(group,condition,f,direction,record,matched=-1):
                assert len(record["rows"])==12
                t["runs"].append(dict(**key,group=group,condition=condition,form=f,d=direction,
                      previous=matched,**{k:record[k]for k in ("initial","start","end","issued","inputs")}))
                for j,q in enumerate(record["rows"]):
                    z=dict(**key,group=group,condition=condition,form=f,d=direction,j=j)
                    for k,item in q.items():
                        if isinstance(item,dict):z.update({k+"_"+s:val for s,val in item.items()})
                        else:z[k]=item
                    by[group].append(z)
                    t["rows"].append(z)
            for j,g in enumerate(("plain","add","symbol","other")):observe(g,j,"clean",-1,d["clean"][j])
            observe("reset",0,"clean",-1,d["reset"])
            for f,b in PANELS:
                stem=f+"_"+str(b)
                observe("first",-1,f,b,d["branches"][stem])
                for k in range(4):
                    s=stem+"_"+str(k)
                    q=d["branches"][s]
                    ok=-1
                    if past:
                        src=v/(s+".json")
                        row=report.read(src)
                        assert receipt[s]==report.FILES[src.as_posix()]
                        ok=int(row["initial"]==q["context"]and row["before"]==q["initial"]
                               and row["after"]==q["end"]and w.stamp(row["aside"])==q["issued"])
                    observe("both",k,f,b,q,ok)
            total={}
            for g,rows in by.items():
                freqs=Counter(z["reply"]for z in rows)
                values={k:sum(z[k]for z in rows)for k in ("word","digit","mention","blank","ended","invalid")}
                total[g]=values["word"]
                t["panels"].append(dict(**key,group=g,n=len(rows),different=len(freqs),mode=max(freqs.values()),**values))
            a0=by["plain"][0]["word"]
            compared=sum(q["previous"]==1 for q in t["runs"][-45:])
            passed=a0 and min(total[q]for q in ("plain","add","symbol"))>=10 and total["both"]*100>=98*384
            t["fits"].append(dict(**key,policy=d["policy"],source=d["setup"],files=w.stamp(d["files"]),mask=d["mask"],
                  exam=report.FILES[(root/"exam.json").as_posix()],replay=report.FILES[(root/"replay.json").as_posix()],
                  seconds=x["seconds"],again=y["seconds"],ticks=x["ticks"],archived=int(past),verified=compared,
                  clean=a0,first=total["first"],double=total["both"],passed=int(bool(passed)and past and compared==32)))
    for k,rows in t.items():
        for n in range(0,len(rows),1250):report.output("sidesum_%s_%02d.csv"%(k,n//1250+1),rows[n:n+1250])
    print("SIDESUM",{k:len(v)for k,v in t.items()})


if __name__=="__main__":emit()
