"""PAGESEAL. Rebuild aggregate measurements from synthetic private visits."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pageseal_run as r
from homeport_scores import report,H,w,Tokenizer,hashed,performance
from test_pageseal_public import aggregate


def detail(tok,plan,base,record):
    q=record["row"]
    z=performance(tok,plan,dict(through=base["visits"][:3]+[q],held=0),{})[-1]
    assert z["slot"]=="chosen"and z["target"]==w.stamp(plan["posts"][3][0])
    v=dict(zip(r.older.LABELS,q["visual"],strict=True))if q["visual"]else{}
    for k,name in zip(("offer","saw","same","broad","accept"),("offered","visible","trace_ok","range_ok","accept")):
        assert record[k]==v.get(name,0)
    return dict(**{k:x for k,x in record.items()if k!="row"},
        **{k:q[k]for k in ("actions","mode","visible","before","result","elapsed","active","accepted","edge",
            "fields","attempts","applied","typed","blocked","waiting","held","missing","submitted","reason")},
        **{k:z[k]for k in ("has_name","name","delivery","ended","right","out","passed","first")},
        sent=w.stamp(q["sent"]),rawpress=q["ink"]["presses"],marks=q["ink"]["marks"],
        nav=len(q["flips"]),late=int(bool(q["ink"]["after"])),issued=w.stamp(q["issued"]))


def collect():
    t=defaultdict(list)
    tok=Tokenizer.from_file(str(H/"v2books/edition1/alphabet.json"))
    for i in (1,2,3):
        p=r.root(Path(),i)
        if not (H/p/"replay.json").exists():continue
        a,b=(report.read(p/(v+".json"))for v in ("exam","replay"))
        x=a["proof"]
        assert x==b["proof"]and x["seed"]==i and x["scripts"]==r.scripts()
        arm=r.hp.site(Path(),i)/"off"
        orig=report.read(arm/"exam.json")["proof"]
        assert orig==report.read(arm/"replay.json")["proof"]and orig["scripts"]==r.hp.scripts()
        assert x["policy"]==orig["policy"]and x["tests"]==hashed(arm/"exam.json")and x["replay"]==hashed(arm/"replay.json")
        t["runs"].append(dict(seed=i,policy=x["policy"],parent=x["tests"],again=x["replay"],scripts=w.stamp(r.scripts()),
            steps=x["steps"],exam=hashed(p/"exam.json"),replay=hashed(p/"replay.json"),seconds=a["seconds"],other=b["seconds"]))
        for f in r.cases.PANELS:
            for j,plan in enumerate(r.cases.cases(f)):
                tag=f+"_%02d"%j
                file=tag+".json"
                assert hashed(p/file)==x["cases"][tag]and hashed(arm/file)==orig["cases"][tag]
                base=report.read(arm/file)
                assert base["layout"]==w.stamp(plan)
                sample=report.read(p/file)
                assert sample["case"]==base["case"]==j
                assert set(sample["decks"])=={z+"_"+a for z,a in r.keys()}
                for stage,z in r.keys():
                    trial=sample["decks"][stage+"_"+z]
                    assert (trial is not None)==(stage in base["save"])
                    if trial is None:continue
                    if z=="usual"and stage!="pause":assert trial["row"]==base["probes"]["name"if stage=="story"else"return"]
                    t["rows"].append(dict(seed=i,panel=f,case=j,stage=stage,kind=z,
                        checkpoint=base["save"][stage]["state"],record=x["cases"][tag],source=orig["cases"][tag],
                        **detail(tok,plan,base,trial)))
    aggregate(t)
    return t


def emit():
    t=collect()
    for k,rows in t.items():
        for z in range(0,len(rows),300):
            report.output("pageseal_%s_%03d.csv"%(k,z//300+1),rows[z:z+300])
    print("PAGESEAL",len(t["runs"]),len(t["rows"]),t["decision"])


if __name__=="__main__":emit()
