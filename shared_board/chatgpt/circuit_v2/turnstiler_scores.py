"""TURNSTILER. Public action classes, no raw practice or evaluation text."""
from collections import defaultdict
from pathlib import Path
import sys,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import turnstiler_run as f
from turnstiler_run import c
from test_turnstiler_public import assess
from broadsheet_scores import report,H,w


def sig(k):return report.FILES[k.as_posix()]


def collect():
    t=defaultdict(list)
    items=c.deck()
    for i in (1,2,3):
        p=f.site(Path(),i)
        if not (H/p/"repeat.json").is_file():continue
        fit,rep=[report.read(p/(v+".json"))for v in ("fit","repeat")]
        v=fit["proof"]
        assert v==rep["proof"]and i==v["seed"]and f.methods()==v["files"]
        assert len(items)==v["count"]and f.code(items)==v["items"]
        parent=f.old.site(Path(),i)
        compare=report.read(parent/"fit.json")["proof"]
        assert v["prior"]==sig(parent/"fit.json")and v["index"]==compare["index"]
        assert v["practice"]==compare["course"]and v["labels"]==compare["label"]
        assert v["practice_n"]==6144 and v["eta"]==.003
        for a in c.ARMS:
            deck={}
            point=dict(seed=i,arm=a)
            ref=compare["runs"][a]
            for m in c.NAMES:
                z=v["methods"][m]
                tag=m+"_"+a
                r=v["runs"][tag]
                assert r["start"]==ref["before"]and r["n"]==ref["n"]
                if m=="old":assert r["finish"]==ref["after"]
                assert w.digest(H/p/(tag+".f32"))==r["finish"]
                report_file=p/(tag+".json")
                data=report.read(report_file)
                assert sig(report_file)==r["body"]and len(data["loss"])==v["steps"]
                scores=data["prob"]
                assert len(scores)==len(items)==len(data["winners"])
                for j,(step,loss,scale)in enumerate(data["loss"]):
                    assert math.isfinite(loss+scale)and step==j+1
                    t["steps"].append(dict(**point,method=m,step=step,loss=loss,norm=scale))
                for winner,q in zip(data["winners"],scores):
                    assert all(0<=u<=1 for u in q)and abs(sum(q)-1)<1.e-5
                    assert q[winner]>=max(q)-1.e-7
                deck[m]=data["winners"]
                t["fits"].append(dict(**point,method=m,**r,fit=sig(p/"fit.json"),replay=sig(p/"repeat.json"),
                    code=c.sign(v["files"]),items=v["items"],parent=v["prior"],practice=v["practice"],
                    index=v["index"],labels=v["labels"],inputs=z["inputs"],exposure=z["exposure"],
                    steps=v["steps"],batch=v["batch"],rate=v["eta"],engine=v["torch"],
                    trained=z["train"]["occupied"],tested=z["test"]["occupied"],**z["weights"],
                    train_empty=z["train"]["empty"],test_empty=z["test"]["empty"],
                    drive=z["train"]["contacts"],seen=z["test"]["contacts"],base=ref["after"],
                    digit=w.stamp(scores),seconds=fit["times"][tag],again=rep["times"][tag],
                    prep=fit["times"][m],other=rep["times"][m]))
            for j,(name,g,truth,line,slot)in enumerate(items):
                t["trials"].append(dict(**point,j=j,panel=name,pair=g,want=truth,slot=slot or "none",
                    prompt=c.sign(line)[:24],**{k:z[j]for k,z in deck.items()}))
    assess(t)
    return t


def emit():
    t=collect()
    for k,v in t.items():
        for j in range(0,len(v),4100):
            report.output("turnstiler_%s_%03d.csv"%(k,1+j//4100),v[j:j+4100])
    print("TURNSTILER",len(t["fits"]),len(t["trials"]),t["gate"])


if __name__=="__main__":emit()
