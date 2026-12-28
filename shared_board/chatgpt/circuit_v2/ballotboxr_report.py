"""BALLOTBOXR. Verify frozen parameters, learning and matched trial replays."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import ballotboxr_counts as count
from loom_counts import buckets,rows
from ballotboxr_run import fit,train,c,place,ALL,code,read,sha,pin
from report import output


def report(h):
    table=dict(runs=[],items=[],curve=[])
    before=buckets(rows("items","cuepostr"),"seed","arm")
    for i in (1,2,3):
        if not all((place(h,i,a)/"repeat.json").exists()for a in ALL):continue
        cases=c.evaluate(c.old.Lexicon(h,i))
        for a in ALL:
            d=place(h,i,a)
            x,y=(read(d/(v+".json"))for v in ("exam","repeat"))
            z=x["proof"]
            assert z==y["proof"]and x["stamp"]==y["stamp"]==pin(z)
            cfg=z["cfg"]
            assert cfg["code"]==code()and cfg["test"]==pin(cases)and cfg["arm"]==a and cfg["seed"]==i
            for v,(p,n,q,r,b)in zip(z["data"],cases,strict=True):
                assert (v["panel"],v["j"],v["line"],v["role"],v["position"])==(p,n,pin(q),r,b)
            tag=dict(seed=i,arm=a)
            items=[]
            for v,w,parent in zip(z["data"],z["flat"],before[i,"before"],strict=True):
                for k in ("line","role","j","panel","address","position","location"):
                    assert v[k]==w[k]==parent[k],k
                if a=="before":assert dict(**tag,**v)==parent
                if a in ("before","end","mean"):assert v==w
                fields=("chosen","confidence_ppm","confident","high","correct")
                data={k:v[k]for k in fields}
                data.update({"flat_"+k:w[k]for k in fields})
                items.append(dict(**tag,panel=v["panel"],j=v["j"],role=v["role"],source=pin(parent),**data))
            graph=[]
            def add(k,b):graph.append(dict(**tag,j=k,ask=b[0],act=b[1],quiet=b[2],other=b[3]))
            if a=="before":
                assert cfg["model"]==cfg["source"]
                more=dict(order="na",spans="na",parity="na",course="na",features="na",first="na",fit="na",final="na",fit_ms=0,adjust=0,replay=0)
            else:
                _,t=train.load(h,i,a)
                pre=read(d/"pre.json")
                m=t["cfg"]
                assert t["mark"]["hash"]==cfg["source"] and pin(m["source"])==cfg["core"]and m["source"]["threader"]==cfg["frozen"]
                add(0,m["before"])
                for v in t["records"]:
                    if "miss"in v:add(v["j"],v["miss"])
                more=dict(order=m["order"],spans=m["spans"],parity=m["parity"],course=m["lessons"],features=m["features"],first=m["start"],fit=sha(d/"fit.json"),
                     final=t["mark"]["file"],fit_ms=round((t["seconds"]+pre["seconds"])*1000),
                     adjust=m["adjust"],replay=t["replay"])
            table["runs"].append(dict(**tag,source=cfg["core"],model=cfg["model"],code=pin(code()),test=cfg["test"],
                 frozen=cfg["frozen"],deck=cfg["deck"],items=pin(items),curve=pin(graph),exam=x["stamp"],
                 repeat=sha(d/"repeat.json"),exam_ms=round(1000*x["seconds"]),repeat_ms=round(1000*y["seconds"]),**more))
            table["curve"].extend(graph)
            table["items"].extend(items)
    table.update(count.total(**table))
    for name,body in table.items():
        for j in range(0,len(body),744):output(f"ballotboxr_{name}_{j//744+1:03d}.csv",body[j:j+744])
    count.verify()


if __name__=="__main__":
    fit.setup()
    report(Path(sys.argv[1]))
