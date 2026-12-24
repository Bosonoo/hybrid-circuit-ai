"""FLYLINING. Require exact trajectory matches before exporting choice indices."""
from pathlib import Path
from collections import defaultdict
import sys,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flylining_run as r
import test_flylining_public as check
from flycontact_scores import report,hashed


def collect():
    for k in ("BRANCHES","MODES","PANELS","CLOCKS","NUMBER"):assert getattr(r,k)==getattr(check,k)
    t=defaultdict(list)
    for i in (1,2,3):
        p=r.site(Path(),i)
        if not(report.DATA/p/"replay.json").is_file():continue
        a,b=[report.read(p/(k+".json"))for k in ("exam","replay")]
        x=a["proof"]
        assert x==b["proof"]and x["seed"]==i and x["code"]==r.script()
        prior=r.g.folder(Path(),i,"slots")/"replay.json"
        y=report.read(prior)["proof"]
        assert x["source"]==hashed(prior) and x["readers"]==y["readers"]and x["holder"]==y["relay"]
        t["runs"].append(dict(seed=i,**x["readers"],holder=x["holder"],source=x["source"],
               scripts=r.seal(json.dumps(x["code"],sort_keys=True).encode()),
               exam=hashed(p/"exam.json"),replay=hashed(p/"replay.json"),
               seconds=a["seconds"],again=b["seconds"]))
        for key,data in sorted(x["tables"].items()):
            m,z,n=key.split("_")
            for j,v in enumerate(data):
                tag=dict(seed=i,mode=m,clock=z,panel=n,j=j)
                old=y["views"][key][j]
                assert old["states"]==v["out"]["bag_raw"]["history"]
                assert old["answers"]==v["out"]["bag_raw"]["result"]
                assert old["levels"]==v["out"]["bag_raw"]["signal"]
                t["blocks"].append(dict(**tag,**{k:v[k]for k in ("seen","reader","levels","judge","opening","extra")}))
                for obs in v["faults"]:t["faults"].append(dict(**tag,**obs))
                for branch,d in sorted(v["out"].items()):
                    assert len(d["choices"])==4
                    for k,s in enumerate(d["choices"]):
                        t["tests"].append(dict(tag,j=4*j+k,branch=branch,choices=s,signal=d["signal"],
                                  history=d["history"],result=d["result"]))
    check.grade(t)
    return t


def emit():
    t=collect()
    for k,d in t.items():
        for j in range(0,len(d),1500):
            report.output("flylining_%s_%03d.csv"%(k,1+j//1500),d[j:j+1500])
    print("FLYLINING",len(t["runs"]),len(t["tests"]),sum(z["specific"]for z in t["decision"]))


if __name__=="__main__":emit()
