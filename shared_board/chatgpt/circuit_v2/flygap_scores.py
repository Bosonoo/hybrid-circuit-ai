"""FLYGAP. Verify the private records and publish only hashes, counts and choice patterns."""
import sys,json
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flygap_run as run
import test_flygap_public as grader
from flytale_scores import report,hashed,compact,seal


def collect():
    for k in ("PANELS","CLOCKS","MODES","CHECK"):assert getattr(run,k)==getattr(grader,k)
    t=defaultdict(list)
    for i in (1,2,3):
        for a,modes in run.MODES.items():
            path=run.folder(Path(),i,a)
            if not(report.DATA/path/"replay.json").is_file():continue
            x,y=[report.read(path/(q+".json"))for q in ("exam","replay")]
            z=x["proof"]
            tag=dict(seed=i,arm=a)
            assert z==y["proof"]and z["code"]==run.script()and tag.items()<=z.items()
            parent=run.prior.site(Path(),i,a,"joint")/"replay.json"
            assert report.read(parent)["proof"]["relay"]==z["relay"]and hashed(parent)==z["source"]
            t["runs"].append(dict(**tag,**z["readers"],relay=z["relay"],source=z["source"],
                scripts=seal(json.dumps(z["code"],sort_keys=True).encode()),
                exam=hashed(path/"exam.json"),replay=hashed(path/"replay.json"),
                seconds=x["seconds"],again=y["seconds"]))
            assert len(z["views"])==len(run.CLOCKS)*len(modes)*len(run.PANELS)
            for m in modes:
                for g in run.CLOCKS:
                    for p in run.PANELS:
                        lab=dict(**tag,mode=m,clock=g,panel=p)
                        for j,b in enumerate(z["views"]["_".join((m,g,p))]):
                            key=dict(**lab,j=j)
                            t["blocks"].append(dict(**key,**{f:b[f]for f in
                                  ("events","seen","judge","length","reader","levels","states","answers")},
                                  result=seal(json.dumps(b["data"],sort_keys=True).encode())))
                            assert bool(b["resume"])==(j==0 and p==run.CHECK)
                            if b["resume"]:
                                assert seal((report.DATA/path/(m+"_"+g+".npy")).read_bytes())==b["resume"]["file"]
                                t["restore"].append(dict(**key,**b["resume"]))
                            compact(t,lab,b,j)
    grader.grade(t)
    return t


def emit():
    t=collect()
    for name,data in t.items():
        n=2500 if name=="groups"else 850
        for j in range(0,len(data),n):
            report.output("flygap_%s_%03d.csv"%(name,j//n+1),data[j:j+n])
    print("FLYGAP",len(t["runs"]),len(t["groups"]),t["mechanism"])


if __name__=="__main__":emit()
