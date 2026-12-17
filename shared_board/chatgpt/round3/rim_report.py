"""R3STILLR. Count reaches and locate failures at each step of vision."""
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from rim_exam import B,T,TAGS,CODE,OUT,TESTS,SEED,STRESS
from still_report import groups,summary,limits
from mep_exam import load
from canvas_report import write


def report():
    root=OUT/CODE
    rows=[]
    samples=[]
    lessons={}
    first={}
    for tag in TAGS:
        test=load(root/(tag+"_test.json"))
        s=int(tag[-1])
        samples.append(dict(model=tag[0],seed=s,**summary(test)))
        assert test["panels"]==[tag+"_"+k+"_"+m+".json" for m,k in TESTS]
        for filename,(arm,k) in zip(test["panels"],TESTS,strict=True):
            mode="edges" if arm=="retry" else arm
            fit=load(OUT/"R3STILL"/(tag+"_fit.json") if mode=="previous" else root/(tag+"_"+mode+"_fit.json"))
            d=load(root/filename)
            assert fit["model"]==d["model"] and d["tag"]==tag and d["arm"]==arm
            assert fit["parameters"]==1313 and fit["steps"]==1600 and fit["worlds"]==8192
            assert lessons.setdefault((mode,s),fit["practice"])==fit["practice"]
            assert d["style"]==k and d["n"]==B and d["begin"]==first.setdefault(k,d["begin"])
            short=k in ("faint","light","trace","shutter")
            assert d["ticks"]==len(d["ns"])==(110 if short else T)
            assert d["seed"]==(STRESS if short else SEED)
            assert d["recovered"] and d["state"]==(16397 if mode=="edges" else 12301)
            assert all(0<=m<=length for length,m in d["rests"])
            for r in d["events"]:
                assert r["cold"]==(r["start"]==0)
                assert r["hit"] is None or 1<=r["hit"]<=151
                assert not r["stop"] or r["hit"] is not None
            scores=groups(d)
            fail=limits(scores,"faint" if short else k)
            if k in ("light","faint","trace") and scores["quiet"]<99:
                fail.append("quiet")
            rows.append(dict(model=tag[0]+arm,seed=s,style=k,**scores,bytes=d["state"],
                             passed=int(not fail),failed="|".join(fail)))
        print(tag,"checked")
    write(root/"per_panel.csv",rows)
    write(root/"latency.csv",samples)


if __name__=="__main__":
    torch.set_num_threads(1)
    report()
