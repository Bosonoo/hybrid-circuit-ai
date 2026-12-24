"""TWINASKR. Verified numeric comparisons only."""
from collections import defaultdict
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import twinaskr_run as r
from twinaskr_run import w,cell
from test_twinaskr_public import assess
from broadsheet_scores import report,H


def sig(k):return report.FILES[k.as_posix()]


def collect():
    t=defaultdict(list)
    tests=cell.old.panel()
    extra=cell.new()
    for i in (1,2,3):
        p=r.site(Path(),i)
        if not (H/p/"repeat.json").is_file():continue
        fit,rep=[report.read(p/(v+".json"))for v in ("fit","repeat")]
        v=fit["proof"]
        assert v==rep["proof"] and i==v["seed"] and r.scripts()==v["scripts"]
        assert r.code(tests)==v["old"] and r.code(extra)==v["new"]
        previous=r.prior.site(Path(),i)
        ref=report.read(previous/"fit.json")["proof"]
        assert v["prior"]==sig(previous/"fit.json") and v["schedule"]==ref["index"]
        assert v["lessons"]==ref["courses"]["joint"]["image"]
        deck={}
        for a in r.ARMS:
            z=v["runs"][a]
            file=p/(a+".json")
            data=report.read(file)
            assert z["record"]==sig(file) and z["after"]==w.digest(H/p/(a+".f32"))
            if a in r.prior.ARMS:
                assert z["after"]==ref["runs"]["joint_"+a]["finish"]
                assert data["original"]["winners"]==report.read(previous/("joint_"+a+".json"))["winners"]
            known=0
            for j,(step,loss,norm)in enumerate(data["steps"],1):
                assert step==j and math.isfinite(loss+norm)
                t["steps"].append(dict(seed=i,arm=a,step=j,loss=loss,norm=norm))
                known+=1
            assert known==(0 if a in r.prior.ARMS else 512)
            deck[a]=[]
            for k,s in (("original",tests),("extra",extra)):
                row=data[k]
                assert len(s)==len(row["prob"])==len(row["winners"])
                for win,prob in zip(row["winners"],row["prob"]):
                    assert abs(sum(prob)-1)<1.e-5 and min(prob)>=0 and max(prob)-prob[win]<=1.e-7
                deck[a].extend(row["winners"])
            t["fits"].append(dict(seed=i,arm=a,n=z["n"],state={"ordered":24,"gru":16}.get(a,48),
                start=z["start"],after=z["after"],record=z["record"],fit=sig(p/"fit.json"),
                replay=sig(p/"repeat.json"),prior=v["prior"],lessons=v["lessons"],schedule=v["schedule"],
                versioned=w.stamp(v["scripts"]),older=v["old"],new=v["new"],inputs=v["panel"],
                initial=max(v["initial"].values()),residual=v["initial"]["residual"],
                single=z["checks"].get("single",0),swapped=z["checks"].get("swapped",0),
                steps=known,batch=r.f.BATCH,rate=r.f.RATE,seconds=fit["times"][a],again=rep["times"][a]))
        for j,(name,g,truth,line,slot)in enumerate(tests+extra):
            t["trials"].append(dict(seed=i,j=j,panel=name,pair=g,want=truth,slot=slot or "none",
                 prompt=cell.old.c.sign(line)[:24],**{k:z[j]for k,z in deck.items()}))
    assess(t)
    return t


def emit():
    t=collect()
    for k,v in t.items():
        for j in range(0,len(v),4200):
            report.output("twinaskr_%s_%03d.csv"%(k,1+j//4200),v[j:j+4200])
    print("TWINASKR",len(t["fits"]),t["decisions"])


if __name__=="__main__":emit()
