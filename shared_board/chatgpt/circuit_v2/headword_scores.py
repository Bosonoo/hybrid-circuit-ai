"""Recover HEADWORD's exact original strings from their local signed course."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import headword_run as run
from headword_run import c,w,np
import headword_totals as scores
import report

ROOT=report.DATA.resolve()


def read(path):return report.read(path.relative_to(ROOT))


def study(t,i):
    ready=[a for a in c.FITS if (run.place(ROOT,i,a)/"replay.json").is_file()]
    if not ready:return
    sample=c.examples(i)
    tok=run.original.cases.check(ROOT)
    _,course,_,parents=run.original.parent.paths(ROOT,i)
    assert w.digest(course/"dialogue.i16")==read(course/"deck.json")["payload"]["dialogue.i16"]
    index=read(course/"branches.json")
    archive=np.fromfile(course/"dialogue.i16",dtype="<i2").reshape(1024,8,768)
    for a in ready:
        path=run.place(ROOT,i,a)
        exam,replay=[read(path/(f+".json"))for f in ("exam","replay")]
        x=exam["proof"]
        assert x==replay["proof"] and x["arm"]==a and x["seed"]==i
        assert x["reader"]==w.digest(run.original.dustjacket.folder(ROOT,i)/"result.json")
        assert all(w.digest(Path(__file__).with_name(k+".py"))==v for k,v in x["code"].items())
        parent=parents/("author_"+a)
        assert x["verified"]==w.digest(parent/"loaded.json")
        assert x["model"]==read(parent/"loaded.json")["identity"]
        assert x["source"]==w.digest(course/"branches.json")
        assert len(x["scenes"])==10
        t["runs"].append(dict(seed=i,arm=a,model=x["model"],code=w.stamp(x["code"]),
                 duration=exam["seconds"],again=replay["seconds"],verified=x["verified"],
                 exam=w.digest(path/"exam.json"),replay=w.digest(path/"replay.json")))
        for j in range(10):
            p=path/f"panel{j}.json"
            assert w.digest(p)==x["scenes"][str(j)]
            data=read(p)
            assert len(data["rows"])==64 and data["maxdiff"]<.001
            inputs=run.join(tok,archive,index,c.panel(sample,j))
            assert data["inputs"]==w.stamp(inputs) and data["symbols"]==sum(map(len,inputs))
            t["records"].append(dict(seed=i,arm=a,j=j,proof=x["scenes"][str(j)],
                **{k:v for k,v in data.items()if k!="rows"}))
            t["items"].extend(dict(seed=i,arm=a,**v)for v in data["rows"])
        scores.effects(t,i,a)


def emit():
    t=defaultdict(list)
    for i in range(1,4):study(t,i)
    for k,rows in t.items():
        for start in range(0,len(rows),720):
            report.output(f"headword_{k}_{start//720+1:02d}.csv",rows[start:start+720])
    print("HEADWORD",{k:len(v)for k,v in t.items()})


if __name__=="__main__":emit()
