"""FLYWHO. Account for all frozen two-question branches and verify replay."""
from collections import defaultdict
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from rattan_scores import report,digest,read,ROOT
import flywho_run as f
from test_flywho_public import compute,COMBOS


def collect(past=None):
    t=defaultdict(list)
    assert COMBOS==f.COMBOS
    for i in (1,2,3):
        for k in f.c.KINDS:
            for a in f.c.ARMS:
                p=f.site(ROOT,i,k,a)
                if not (p/"replay.json").exists():continue
                root=f.ask.site(ROOT,i,k,a)
                s,x,y=[read(p/(n+".json"))for n in ("check","exam","replay")]
                v=x["proof"]
                assert v==y["proof"]and v["code"]==f.code()and v["check"]==digest(p/"check.json")
                assert v["prior"]==digest(root/"replay.json")
                parent=read(root/"replay.json")["proof"]
                assert parent==read(root/"exam.json")["proof"]and parent["net"]==v["net"]
                assert {**v,"groups":v["groups"][:1]}=={**s["proof"],"check":v["check"]}
                assert (v["seed"],v["reader"],v["arm"])==(i,k,a)
                key=dict(seed=i,reader=k,arm=a)
                t["runs"].append(dict(**key,net=v["net"],prior=v["prior"],check=v["check"],
                    script=v["code"]["study"],exam=digest(p/"exam.json"),
                    replay=digest(p/"replay.json"),seconds=x["seconds"],again=y["seconds"]))
                for j,r in enumerate(v["groups"]):
                    assert len(r["trials"])==len(COMBOS)
                    for tag,g,b in COMBOS:
                        t["items"].append(dict(**key,j=j,tag=tag,goal=g,holder=b,
                            **{u:m for u,m in r.items()if u!="trials"},**r["trials"][tag+str(g)+str(b)]))
    compute(t,past)
    return t


def emit():
    t=collect()
    for k,data in t.items():
        for j in range(0,len(data),600):
            report.output("flywho_%s_%03d.csv"%(k,1+j//600),data[j:j+600])
    print("FLYWHO",len(t["runs"]),t["decision"])


if __name__=="__main__":emit()
