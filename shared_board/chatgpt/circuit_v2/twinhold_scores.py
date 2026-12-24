"""Check the original output files before exporting decision and logit evidence."""
from collections import defaultdict
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import twinhold_run as r
from twinhold_run import w,cases
from test_twinhold_public import assess
from broadsheet_scores import report,H


def sig(k):return report.FILES[k.as_posix()]


def index(x):
    assert len(x)==3 and all(map(math.isfinite,x))
    return max(range(3),key=x.__getitem__)


def margin(x,truth):
    return round(1000000*(x[truth]-max(v for i,v in enumerate(x)if i!=truth)))


def collect():
    t=defaultdict(list)
    prior=r.old.cell.old.panel()+r.old.cell.new()
    deck=list(cases.cards())
    for i in (1,2,3):
        p=r.site(Path(),i)
        if not(H/p/"repeat.json").is_file():continue
        fit,rep=[report.read(p/(v+".json"))for v in ("fit","repeat")]
        v=fit["proof"]
        assert v==rep["proof"] and v["seed"]==i and r.scripts()==v["scripts"]
        parent=r.prior.site(Path(),i)
        ref=report.read(parent/"fit.json")["proof"]
        assert sig(parent/"fit.json")==v["prior"] and v["schedule"]==ref["index"]
        assert ref["courses"]["joint"]["image"]==v["lessons"]
        assert v["old"]==r.code(prior) and v["new"]==r.code(deck)==cases.sig(deck)
        older={}
        for a in r.ARMS:
            z=v["runs"][a]
            fp=p/(a+".json")
            q=report.read(fp)
            assert z["record"]==sig(fp) and w.digest(H/p/(a+".f32"))==z["after"]
            if a in r.prior.ARMS:assert z["after"]==ref["runs"]["joint_"+a]["finish"]
            older[a]=q["earlier"]
            assert len(older[a])==len(prior)
            for j,loss,norm in q["steps"]:
                assert math.isfinite(loss+norm)
                t["steps"].append(dict(seed=i,arm=a,j=j,loss=loss,norm=norm))
            t["fits"].append(dict(seed=i,arm=a,steps=len(q["steps"]),rate=r.f.RATE,batch=r.f.BATCH,
                **z,versioned=w.stamp(v["scripts"]),fit=sig(p/"fit.json"),repeat=sig(p/"repeat.json"),
                fixture=v["initial"].get(a,0),deck=v["new"],inputs=v["panel"],prior=v["prior"],
                course=v["lessons"],schedule=v["schedule"],seconds=fit["times"][a],repeat_seconds=rep["times"][a]))
            log=q["fresh"]
            assert all(len(u)==len(deck)for u in log.values())
            for j,(_,g,y,line,_)in enumerate(deck):
                x=log["before"][j]
                u=log["after"][j]
                t["turns"].append(dict(seed=i,arm=a,j=j,group=g,label=y,prompt=cases.sig(line)[:24],
                    prefix=index(x),choice=index(u),swap=index(log["swap"][j])if "swap"in log else -1,
                    start=margin(x,y),end=margin(u,y)))
        for j,(name,g,y,s,_)in enumerate(prior):
            t["previous"].append(dict(seed=i,j=j,panel=name,group=g,want=y,prompt=cases.sig(s)[:24],
                **{a:q[j] for a,q in older.items()}))
    assess(t)
    return t


def emit():
    t=collect()
    for k,rows in t.items():
        for j in range(0,len(rows),5600):
            report.output("twinhold_%s_%03d.csv"%(k,1+j//5600),rows[j:j+5600])
    print("TWINHOLD",len(t["fits"]),t["marks"])


if __name__=="__main__":emit()
