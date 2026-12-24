"""Read only measured summaries and their score receipts. No text or identifiers."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from test_readmeter_public import recalc
from education_scores import has,indexed,w


def collect(t,i,arm):
    root=Path(f"v2readmeter{i}")/arm
    origin=Path(f"v2blueleaf{i}")/arm
    script=w.digest(Path(__file__).with_name("readmeter_run.py"))
    for path in sorted((report.DATA/root).glob("n*_repeat.json"),key=lambda p:int(p.name[1:].split("_")[0])):
        step=int(path.name[1:].split("_")[0])
        x,a=indexed(root/f"n{step}_exam.json")
        y,b=indexed(root/path.name)
        r=x["proof"]
        assert y["proof"]==r and (r["seed"],r["file"],r["n"])==(i,arm,step)
        assert r["script"]==script
        p,h=indexed(origin/("start.json"if not step else f"record{r['window']}.json"))
        ref=p["dev"if not step else "eval"]["scores"]
        assert r["score"]==ref and r["teacher"]==h and r["writer"]==p["writer"]
        assert r["config"]==(w.stamp(p["meta"])if not step else p["config"])
        tag=dict(seed=i,arm=arm,step=step)
        t["runs"].append(dict(**tag,window=r["window"],writer=r["writer"],teacher=h,code=script,
              score=ref["proof"],audit=r["audit"],trial=a,again=b,elapsed=x["elapsed"],replay=y["elapsed"],
              total=x["seconds"],total_replay=y["seconds"]))
        for j,(n,m,u,s,v,l,c)in enumerate(r["counts"]):
            assert all(k==int(k)for k in (n,m,u))
            t["cells"].append(dict(**tag,cell=j,part=("opening","early","later","end")[j%4],
                 cross=(j//4)%2,many=(j//8)%2,size=j//16,labels=int(n),correct=int(m),guessed_stop=int(u),
                 loss=s,pstop=v,actual=l,confident=c))


def emit():
    t=defaultdict(list)
    for seed in (1,2,3):
        for arm in ("instruction_following","chat"):collect(t,seed,arm)
    recalc(t)
    for k,rows in t.items():
        for j in range(0,len(rows),700):
            report.output("readmeter_%s_%03d.csv"%(k,1+j//700),rows[j:j+700])
    print("READMETER",len(t["runs"]),len(t["changes"]))
