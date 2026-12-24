"""CAMPFIRE. Grade the actual unassisted tapes twice. Retain raw drafts privately."""
from collections import defaultdict
import sys
import re
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import campfire_run as trial
from campfire_run import w,b,blue,torch,Tokenizer
from education_scores import HOME,indexed,has,report
from test_campfire_public import check,topics


# Concrete topic terms fixed after inspection of the first two long outputs.
TOPICS=("tree road","child pit","boat","hiker hikers","boat","apple tree","letter drawer",
        "sheep flock","kite","sail island","guests bread","tunnel")


def locate(t,tape,tok,mask,key,rows):
    for swap in (0,1):
        batch=tape[str(swap)]
        stories=trial.decode(batch["story"][0],tok,mask,trial.c.CAP)
        for m,a in zip(trial.c.rows(swap),stories,strict=True):
            j=m["j"]
            r=rows[12*swap+j]
            assert (r["j"],r["swap"])==(j,swap)
            wds=trial.score.c.words(a["text"])
            assert len(wds)==r["words"]and w.stamp(a["ids"])==r["fingerprint"]
            for u in range(4):
                part=wds[len(wds)*u//4:len(wds)*(u+1)//4]
                feature={k:part.count(m[k].lower())for k in ("worker","other","tool","bad","effect")}
                feature["topic"]=sum(x in TOPICS[j].split()for x in part)
                feature["bad_plural"]=part.count(m["bad"]+"s")
                t["parts"].append(dict(**key,j=j,swap=swap,q=u,n=len(part),**feature))


def one(t,group,tok,seed,ids,mask):
    found=re.fullmatch("([a-z_]+)([0-9]+)",group.name)
    arm,n=found[1],int(found[2])
    path=trial.folder(Path("."),seed,arm,n)
    assert HOME/path==group
    key=dict(seed=seed,arm=arm,step=n)
    rec,source=indexed(path/"exam.json")
    x=rec["proof"]
    assert all(x[k]==v for k,v in key.items())
    pending=not has(path/"repeat.json")
    t["coverage"].append(dict(**key,evidence=source,verified=int(not pending)))
    if pending:return
    replay,again=indexed(path/"repeat.json")
    assert replay["proof"]==x
    assert x["cases"]==trial.CASES and x["rng"]==trial.RANDOM
    for k,v in x["code"].items():
        assert w.digest(Path(__file__).with_name(k+".py"))==v
    deck=[trial.inputs(trial.c.rows(a),ids)for a in (0,1)]
    assert w.stamp(deck)==x["passed"]
    d=Path(f"v2blueleaf{seed}" if arm in blue.data.FILES else f"v2worldschool{seed}")/arm
    p,short=indexed(d/f"eval{n}_repeat.json")
    assert p["proof"]["whole"]==x["writer"]
    tape,history=indexed(path/"voices.json")
    assert history==x["actual"]and w.stamp(tape)==x["tickets"]
    rows=trial.grade(tape,tok,mask)
    assert rows==x["items"] and trial.totals(rows)==x["summary"]
    locate(t,tape,tok,mask,key,rows)
    t["visits"].extend(dict(**key,**a)for a in rows)
    t["exams"].append(dict(**key,writer=x["writer"],first=source,again=again,short=short,
                    cases=x["cases"],draws=x["rng"],code=w.stamp(x["code"]),tickets=x["tickets"],
                    decks=x["passed"],tape=history,clock=x["clock"],ticks=x["ticks"],
                    time=rec["seconds"],repeat_time=replay["seconds"],
                    temperature=max(rec["temperatures"]+replay["temperatures"])))
    t["scores"].append(dict(**key,**x["summary"]))


def emit():
    trial.fixture()
    tok=Tokenizer.from_file(str(HOME/"v2books/edition1/alphabet.json"))
    ids=b.encoder(HOME)
    t=defaultdict(list)
    for i in (1,2,3):
        cfg,_=indexed(Path(f"v2seafoldcourse{i}")/"queries.json")
        mask=torch.tensor(cfg["legal"],dtype=torch.bool)
        for f in sorted((HOME/f"v2campfire{i}").glob("*/exam.json")):
            one(t,f.parent,tok,i,ids,mask)
    t["grounding"]=topics(t)
    check(t)
    for k,rows in t.items():
        for j in range(0,len(rows),672):
            report.output("campfire_%s_%03d.csv"%(k,1+j//672),rows[j:j+672])
    print("CAMPFIRE",[(k,len(x))for k,x in t.items()])


if __name__=="__main__":emit()
