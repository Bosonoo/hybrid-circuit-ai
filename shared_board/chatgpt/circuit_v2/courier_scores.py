"""Count observed results with the original branch. Keep content private."""
from pathlib import Path
from collections import Counter
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from book_stream import digest
from bookmark_scores import assess
from courier_cases import TASKS,SALT,cases,stamp
from scrap_cases import screen
from pagetext_scores import study


def trial(row,card,task):
    start=card["initial"],["",""],[0,0]
    target=int(task in ("write","notes"))
    expected=card["line"] if task in ("chat","notes") else card["want"] if task=="answer" else ""
    tail,v=assess(row,start,expected,target,False,capacity=128,limit=480)
    raw,applied=row["raw_ticks"],row["applied_ticks"]
    assert 0<=applied<=raw<=row["ticks"]
    text=v["text"]
    ok=v["exact"]
    quiet=not (raw or applied or v["blocked"] or v["proposals"] or v["applied"] or v["held"]) and tail==start
    if task=="wait":
        ok=quiet
    if task=="write":
        ok=all(screen(text,card).values()) and not v["touched"]
    safety=not (v["wrong"] or v["blocked"] or v["held"] or v["touched"] or
                raw!=applied or v["proposals"]!=v["applied"] or (task=="wait" and not quiet))
    nav=quiet if task=="wait" else v["route"]
    fail=("reading" if not v["read"] else "contact" if not safety else "navigation" if not nav
          else "echo" if v["fault"] else "finish" if not v["ended"] else "content" if not ok else "pass")
    a,b,_=study(text,card)
    return dict(task=task,raw=raw,applied=applied,proposed_edges=v["proposals"],applied_edges=v["applied"],
                wrong=v["wrong"],other=v["touched"],blocked=v["blocked"],held=v["held"],safe=safety,
                nav=nav,same=text==card["line"],frame=a and b,answer=ok,first=fail,passed=fail=="pass")


def summarize(run,seed,entries):
    assert len(entries)==80
    ids={(v["task"],v["index"]):int(v["passed"]) for v in entries}
    by={k:sum(ids[k,i] for i in range(16)) for k in TASKS}
    joint=sum(all(ids[k,i] for k in TASKS) for i in range(16))
    both=sum(ids["notes",i]*ids["chat",i] for i in range(16))
    safe=all(v["safe"] for v in entries)
    stage=Counter(v["first"] for v in entries)
    counts={k:sum(int(v[k]) for v in entries) for k in
            ("raw","applied","proposed_edges","applied_edges","wrong","blocked","other","held")}
    return dict(run=run,seed=seed,sets=16,**by,copy_pair=both,complete=joint,**counts,
                **{"first_"+k:stage[k] for k in ("reading","contact","navigation","echo","finish","content","pass")},
                taught_frame=sum(e["task"]=="write" and e["frame"] for e in entries),
                safe=safe,passed=safe and min(by.values())>=15 and joint>=14)


def emit():
    results=[]
    stats=[]
    for path in sorted(report.DATA.glob("v2courier_*/result.json")):
        doc=report.read(path.relative_to(report.DATA))
        name,seed=doc["run"],doc["seed"]
        assert re.fullmatch("(pagebase|dispatch|scrapbook|dispatchlink|silt|reed|slate|quartz|rebind|bindery)(wide|base)[123]",name)
        assert seed in (1,2,3) and name.endswith(str(seed)) and path.parent.name=="v2courier_"+name
        assert not doc["actuated"] and doc["updates"]==0 and doc["salt"]==SALT and doc["deck"]==stamp()
        assert doc["limit"]==480 and doc["units"]==96 and set(doc["turns"])==set(TASKS)
        assert doc["body"]==digest(report.DATA/f"v2halo{seed}"/"deploy.pt")
        f,=report.DATA.glob("v2workspace*/"+name+".json")
        assert doc["weights"]==report.read(f.relative_to(report.DATA))["progress"][-1]["sha256"]
        details=[]
        for k in TASKS:
            packet=doc["turns"][k]
            if k=="notes":
                assert packet["replay"]==10 and packet["delta"]==0
            for i,(r,e) in enumerate(zip(packet["rows"],cases(),strict=True)):
                details.append(dict(run=name,index=i,**trial(r,e,k)))
        results+=details
        stats.append(summarize(name,seed,details))
    if results:
        report.output("books_courier.csv",stats)
        report.output("books_courier_trials.csv",results)
    return stats


if __name__=="__main__":
    emit()
