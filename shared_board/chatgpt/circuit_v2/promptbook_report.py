"""PROMPTBOOK. Export signed receipts and anonymised branch scores."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows
import promptbook_counts as grade
import promptbook_run as test
from promptbook_cases import BRANCH,deck,pin
from brocade_report import answer
from brocade_verify import Lexicon
from report import output


def annotate(events,i,a,lex,limit):
    assert set(events)=={"0","12"}
    for j,(_,roles,tasks,_)in enumerate(deck()):
        k=j%12
        log=events[str(j-k)]
        assert set(log["tasks"])==set(BRANCH)
        def get(x):return answer(x,k,lex,limit)
        op=get(log["received"])
        for kind,ask in zip(BRANCH,tasks,strict=True):
            b=log["tasks"][kind]
            s,f=get(b["output"]),get(b["next"])
            yield grade.judged(i,a,j,kind,roles,ask,op,s,f)


def writer(home,i):
    d=test.folder(home,i)
    x,y=(test.read(d/(v+".json"))for v in ("exam","repeat"))
    p=x["proof"]
    assert p==y["proof"]and pin(p)==x["stamp"]==y["stamp"]and p["files"]==test.files()
    assert p["limit"]==test.LIMIT and p["deck"]==test.PIN==pin(deck())and p["seed"]==i
    ref,=[r for r in rows("writers","keystone")if r["arm"]==test.ARM and r["seed"]==i]
    assert ref["exam"]==p["base"]and ref["model"]==p["model"]["model"]
    items=list(annotate(p["events"],i,test.ARM,Lexicon(home,i),test.LIMIT))
    return dict(seed=i,arm=test.ARM,model=ref["model"],base=p["base"],deck=p["deck"],
        files=pin(p["files"]),exam=pin(p),repeat=test.sha(d/"repeat.json"),items=pin(items),steps=p["steps"],
        peak=max(x["peak"],y["peak"]),temp=max(x["temp"],y["temp"]),first_ms=round(x["seconds"]*1000),
        repeat_ms=round(y["seconds"]*1000)),items


def publish(prefix,runs,items):
    for key,v in dict(runs=runs,items=items,**grade.total(runs,items)).items():
        for j in range(0,len(v),432):output(f"{prefix}_{key}_{j//432+1:03d}.csv",v[j:j+432])
    grade.verify(prefix)


def report(home):
    runs=[];items=[]
    for i in (1,2,3):
        if not (test.folder(home,i)/"repeat.json").exists():continue
        r,v=writer(home,i)
        runs.append(r);items.extend(v)
    publish("promptbook",runs,items)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
