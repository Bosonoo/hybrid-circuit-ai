"""TWINASK. Public evidence contains no text from private runs or numerical parameters."""
from collections import defaultdict
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import twinask_run as r
from twinask_run import c,f,w
from test_twinask_public import assess
from broadsheet_scores import report,H


def sig(k):return report.FILES[k.as_posix()]


def collect():
    t=defaultdict(list)
    items=c.panel()
    for i in (1,2,3):
        p=r.site(Path(),i)
        if not (H/p/"repeat.json").is_file():continue
        fit,rep=[report.read(p/(v+".json"))for v in ("fit","repeat")]
        v=fit["proof"]
        assert v==rep["proof"] and i==v["seed"] and r.files()==v["files"]
        assert r.code(items)==v["items"] and v["test"]==r.stamp(r.live.encode([x[3] for x in items]).numpy())
        parent=f.old.site(Path(),i)
        earlier=report.read(parent/"fit.json")["proof"]
        assert v["parent"]==sig(parent/"fit.json") and v["courses"]["original"]["practice"]==earlier["course"]
        assert v["labels"]==earlier["label"] and v["courses"]["original"]["image"]==earlier["image"]
        courses,ids,changes=c.make(i,items)
        assert v["index"]==r.stamp(ids.numpy()) and v["selected"]==r.code(changes)
        for a in r.ARMS:
            deck={}
            ratios={}
            tag=dict(seed=i,arm=a)
            for m in c.METHODS:
                name=m+"_"+a
                z=v["runs"][name]
                lesson=v["courses"][m]
                assert lesson["practice"]==r.code(courses[m])
                assert z["arm"]==a and z["method"]==m and z["start"]==earlier["runs"][a]["before"]
                rec=p/(name+".json")
                row=report.read(rec)
                assert z["body"]==sig(rec) and z["finish"]==w.digest(H/p/(name+".f32"))
                assert len(row["winners"])==len(row["prob"])==len(items)
                assert len(row["steps"])==v["steps"]
                for step,loss,norm in row["steps"]:
                    assert math.isfinite(loss+norm)
                    t["steps"].append(dict(**tag,method=m,step=step,loss=loss,norm=norm))
                for win,prob in zip(row["winners"],row["prob"]):
                    assert abs(sum(prob)-1)<1.e-5 and min(prob)>=0 and max(prob)-prob[win]<=1.e-7
                deck[m]=row["winners"]
                ratios["ratio_"+m]=[format(max(b,c)/(a+max(b,c)) if a+max(b,c)>0 else 0.,".17e")
                    for a,b,c in row["prob"]]
                t["fits"].append(dict(seed=i,**z,**lesson,fit=sig(p/"fit.json"),replay=sig(p/"repeat.json"),
                    files=c.c.sign(v["files"]),items=v["items"],parent=v["parent"],index=v["index"],labels=v["labels"],
                    selected=v["selected"],inputs=v["test"],exposure=lesson["image"],steps=v["steps"],
                    batch=v["batch"],rate=v["rate"],macs=z["total"],slots=v["batch"]*v["steps"]*10,
                    seconds=fit["times"][name],again=rep["times"][name],version=v["torch"],
                    scores=w.stamp(row["prob"])))
            for j,(name,g,truth,line,slot)in enumerate(items):
                t["trials"].append(dict(**tag,j=j,panel=name,pair=g,want=truth,slot=slot or "none",
                    prompt=c.c.sign(line)[:24],**{k:z[j]for k,z in ratios.items()},**{k:z[j]for k,z in deck.items()}))
    assess(t)
    return t


def emit():
    t=collect()
    for k,v in t.items():
        for j in range(0,len(v),4100):
            report.output("twinask_%s_%03d.csv"%(k,1+j//4100),v[j:j+4100])
    print("TWINASK",len(t["fits"]),t["gate"])


if __name__=="__main__":emit()
