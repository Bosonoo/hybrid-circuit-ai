"""FLYASK. Branch diagnostics with replay and matched parent receipts."""
from collections import defaultdict
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from rattan_scores import report,digest,read,ROOT
import flyask_run as f
from test_flyask_public import compute,MODES


def collect():
    t=defaultdict(list)
    assert MODES==f.ARMS
    for i in (1,2,3):
        for k in f.c.KINDS:
            for a in f.c.ARMS:
                p=f.site(ROOT,i,k,a)
                if not (p/"replay.json").exists():continue
                root=f.parent.root(ROOT,i,k,a)
                s,x,y=[read(p/(n+".json"))for n in ("check","exam","replay")]
                v=x["proof"]
                assert v==y["proof"]and v["code"]==f.code()and v["checked"]==digest(p/"check.json")
                assert v["source"]==digest(root/"replay.json")
                parent=read(root/"replay.json")["proof"]
                assert parent==read(root/"exam.json")["proof"]and parent["net"]==v["net"]
                assert v["holder"]==parent["parents"]["slots"]["source"]
                assert {**v,"groups":v["groups"][:1]}=={**s["proof"],"checked":v["checked"]}
                assert (v["seed"],v["reader"],v["arm"])==(i,k,a)
                key=dict(seed=i,reader=k,arm=a)
                t["runs"].append(dict(**key,net=v["net"],source=v["source"],check=v["checked"],
                    holder=v["holder"],script=v["code"]["reader"],exam=digest(p/"exam.json"),
                    replay=digest(p/"replay.json"),seconds=x["seconds"],again=y["seconds"]))
                for j,r in enumerate(v["groups"]):
                    assert set(r["result"])==set(MODES)
                    for n in MODES:
                        t["items"].append(dict(**key,j=j,mode=n,**{u:m for u,m in r.items()if u!="result"},
                            **r["result"][n]))
    compute(t)
    return t


def emit():
    t=collect()
    for k,data in t.items():
        for j in range(0,len(data),780):
            report.output("flyask_%s_%03d.csv"%(k,1+j//780),data[j:j+780])
    print("FLYASK",len(t["runs"]),t["decision"])


if __name__=="__main__":emit()
