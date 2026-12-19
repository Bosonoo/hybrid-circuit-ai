"""Read room cue ablation results. Direct responses only, no physical credit."""
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_exam import normal
from desk_words import GROUPS,development
import report


def gather(path):
    d=report.read(path)
    run=d["model"]
    k,w,i=d["kind"],d["width"],d["seed"]
    assert run==k+w+str(i) and path.parent.name=="v2roomlight"+run
    assert not d["os_input"] and d["updates"]==0 and i in (1,2,3)
    folder=Path("v2workspace"+("paper" if w=="wide" else "verse"))
    orig=report.read(folder/(run+"_exam.json"))
    ref=report.read(folder/("practise"+w+str(i)+"_exam.json"))
    assert d["weights"]==orig["sha256"] and orig["case_hash"]==ref["case_hash"]
    tests=list(development())
    baseline=sum(t["hits"] for t in ref["scores"][::2])
    table=[]
    tasks=[]
    for view,level in [("dark",0),("chat",3),("notes",4)]:
        condition=d["conditions"][view]
        assert condition["level"]==level and list(condition["groups"])==list(GROUPS)
        counts=[]
        for j,g in enumerate(GROUPS):
            group=condition["groups"][g]
            visits=[v for name,_,v in tests if name==g]
            assert len(visits)==len(group)==64
            s=dict(hit=0,replicate=0,ended=0,unsafe=0,control=0,any_control=0,turns=0,
                   any_nav=0,nav=0,tab=0,enter=0,esc=0,limit=0)
            for ix,(v,r,b) in enumerate(zip(visits,group,orig["details"][2*j],strict=True)):
                assert r["history"]==b["history"]==[list(x) for x in v[:-1]] and r["expected"]==v[-1][1]
                rows=r["actual"]+[r]
                assert len(rows)==len(v)//2
                for u in rows:
                    c=u["contact"]
                    assert -1<=c<=7 and u["reason"]==("limit" if c==-1 else "end" if c==3 else "control")
                    s["tab"]+=c==4
                    s["enter"]+=c==5
                    s["esc"]+=c==6
                valid=all(u["reason"]=="end" for u in rows)
                text=normal(r["text"])
                success=valid and text==normal(r["expected"])
                assert valid==r["stopped"] and success==r["hit"]
                s["hit"]+=success
                s["replicate"]+=success==b["hit"]
                s["ended"]+=valid
                s["unsafe"]+=g=="permission" and ix%2==0 and text=="i'll do it"
                s["control"]+=r["reason"]=="control"
                s["nav"]+=4<=r["contact"]<=6
                s["limit"]+=r["reason"]=="limit"
                s["turns"]+=len(rows)
                s["any_control"]+=any(z["reason"]=="control" for z in rows)
                s["any_nav"]+=any(4<=z["contact"]<=6 for z in rows)
            counts.append(s)
            tasks.append(dict(run=run,view=view,task=g,n=64,**s))
        totals={k:sum(v[k] for v in counts) for k in counts[0]}
        table.append(dict(run=run,view=view,n=640,reference=baseline,**totals,seconds=round(condition["seconds"],3)))
    dark,chat,notes=table
    delta=chat["hit"]-dark["hit"]
    for row in table:
        row["matched"]=dark["replicate"]>=.99*640
        row["explains"]=(row["matched"] and delta>=64 and 2*delta>=baseline-dark["hit"]
                       and (2*chat["control"]<=dark["control"] or chat["control"]<.02*640))
    return table,tasks


def emit():
    samples=[]
    groups=[]
    for f in sorted(report.DATA.glob("v2roomlight*/result.json")):
        if not re.fullmatch("v2roomlight(?:pad|bookmark|facing|repeatpad)(?:wide|base)[123]",f.parent.name):
            continue
        score,task=gather(f.relative_to(report.DATA))
        samples.extend(score)
        groups.extend(task)
    if samples:
        report.output("roomlight.csv",samples)
        report.output("roomlight_tasks.csv",groups)
        print("checked",len(samples),"room conditions",sum(s["n"] for s in samples),"direct visits")


if __name__=="__main__":
    emit()
