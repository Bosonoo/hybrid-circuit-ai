"""CUEPOSTR. Verify frozen parameters, learning and matched trial replays."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import cuepostr_counts as count
from cuepostr_run import fit,train,c,place,ALL,code,read,sha,pin
from report import output


def report(h):
    table=dict(runs=[],items=[],curve=[])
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
            items=[dict(**tag,**v)for v in z["data"]]
            graph=[]
            def add(k,b):graph.append(dict(**tag,j=k,ask=b[0],act=b[1],quiet=b[2],other=b[3]))
            if a=="before":
                assert cfg["model"]==cfg["source"]
                more=dict(course="na",features="na",first="na",fit="na",final="na",fit_ms=0,adjust=0,replay=0)
            else:
                _,t=train.load(h,i,a)
                pre=read(d/"pre.json")
                m=t["cfg"]
                assert t["mark"]["hash"]==cfg["source"] and pin(m["source"])==cfg["core"]and m["old"]==cfg["frozen"]
                add(0,m["before"])
                for v in t["records"]:
                    if "miss"in v:add(v["j"],v["miss"])
                more=dict(course=m["lessons"],features=m["features"],first=m["start"],fit=sha(d/"fit.json"),
                     final=t["mark"]["file"],fit_ms=round((t["seconds"]+pre["seconds"])*1000),
                     adjust=m["adjust"],replay=t["replay"])
            table["runs"].append(dict(**tag,source=cfg["core"],model=cfg["model"],code=pin(code()),test=cfg["test"],
                 frozen=cfg["frozen"],deck=cfg["deck"],items=pin(items),curve=pin(graph),exam=x["stamp"],
                 repeat=sha(d/"repeat.json"),exam_ms=round(1000*x["seconds"]),repeat_ms=round(1000*y["seconds"]),**more))
            table["curve"].extend(graph)
            table["items"].extend(items)
    table.update(count.total(**table))
    for name,body in table.items():
        for j in range(0,len(body),456):output(f"cuepostr_{name}_{j//456+1:03d}.csv",body[j:j+456])
    count.verify()


if __name__=="__main__":
    fit.setup()
    report(Path(sys.argv[1]))
