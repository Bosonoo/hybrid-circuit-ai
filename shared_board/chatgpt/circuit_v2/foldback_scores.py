"""Reproduce all FOLDBACK grades and pair switches from local answers without publishing words."""
from collections import defaultdict
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from foldback_run import (recover,assess,compare,digest,BODY,COURSES,EVENTS,SOURCES,LABELS,
                          atlas,load,CAP)
from longview_scores import ALPHABET,SheetAlphabet

HOME=report.DATA


def fetch(path):
    return report.read(path.relative_to(HOME))


def one(t,arm,i,phase,light,stamp,port,codec):
    q=HOME/("v2foldback"+phase+arm+str(i))
    if not (q/"settings.json").is_file():
        return
    base=HOME/("v2longview"+phase+arm+str(i))
    meta=fetch(base/"settings.json")
    obs=fetch(base/"untouched.json")
    drafts,cfg=recover(HOME,arm,i,phase,meta["origin"],light,stamp)
    assert cfg==fetch(q/"settings.json") and obs["sha256"]==cfg["outputs"]
    tag=dict(arm=arm,seed=i,phase=phase)
    code={f"src_{k}":v for k,v in cfg["code"].items()}
    t["settings"].append(dict(**{k:v for k,v in cfg.items() if k!="code"},**code))
    if not (q/"pause.json").is_file():
        return
    pause=fetch(q/"pause.json")
    assert pause["config"]==digest(q/"settings.json") and pause["sha256"]==digest(q/"paused.pt")
    t["sources"].append(dict(**tag,config=pause["config"],model=cfg["checkpoint"],
              proof=pause["sha256"],drafted=pause["drafted"],**pause["starts"]))
    if not (q/"result.json").is_file():
        return
    rec=fetch(q/"result.json")
    assert rec["config"]==pause["config"] and rec["snapshot"]==digest(q/"pause.json")
    assert rec["sha256"]==digest(q/"replies.private")
    answers=fetch(q/"replies.private")
    assert len(answers)==len(rec["states"])==12
    allrows=[]
    for method in SOURCES:
        for h in EVENTS:
            name=h+"_"+method
            replies=answers[name]
            assert set(replies)==set(LABELS)
            ordered={k:replies[k] for k in LABELS}
            for key,records in ordered.items():
                for j,x in enumerate(records):
                    if method=="direct" and key in ("prop","name"):
                        assert x==drafts[j][h+"_"+key]
                    assert all(8<=z<4096 and port.mask[z] for z in x["ids"])
                    assert codec.decode([z-8 for z in x["ids"]])==x["text"]
                    assert len(x["ids"])<=CAP
                    assert x["reason"]==("limit" if len(x["ids"])==CAP else "end")
                    assert 0<=x["blocked"]<=min(CAP,len(x["ids"])+1)
            states=rec["states"][name]
            assert len(states)==5 and all(len(hash0)==64 for hash0 in states)
            if method=="direct":
                assert states[0]==pause["starts"][h]
            t["paths"].append(dict(**tag,source=method,history=h,before=states[0],
                              **dict(zip(LABELS,states[1:],strict=True))))
            allrows.extend(assess(drafts,ordered,method,h))
    assert allrows==rec["rows"]
    assert len(rec["lights"])==60
    assert {(x["source"],x["j"]) for x in rec["lights"]}=={
        (s,j) for s in SOURCES if s!="direct" for j in range(12)}
    status=compare(allrows)
    assert rec["summary"]==status
    for table,values in (("lights",rec["lights"]),("individual",allrows),
                         *((k,v) for k,v in status.items() if k!="verdict")):
        t[table].extend(dict(**tag,**row) for row in values)
    seen=sum(x["exact"] for x in rec["lights"])
    replayed=0
    if (q/"restart.json").is_file():
        again=fetch(q/"restart.json")
        assert again==dict(config=pause["config"],result=digest(q/"result.json"),
                           branches=144,generated=576,checked=60)
        replayed=1
    test=status["verdict"]
    t["verdict"].append(dict(**tag,**test,optical=seen,restarted=replayed,exposure=rec["seconds"],
            replies=rec["sha256"],digest=digest(q/"result.json"),
            requester_pass=test["useful"]*replayed*int(seen==60),
            wording_pass=test["reading"]*replayed*int(seen==60)))


def emit():
    if not any(HOME.glob("v2foldback*/settings.json")):
        return
    from tokenizers import Tokenizer
    path=HOME/"v2books/edition1/alphabet.json"
    assert digest(path)==ALPHABET
    codec=Tokenizer.from_file(str(path))
    port=SheetAlphabet(path)
    _,stamp=atlas(HOME)
    _,rec=load(HOME/"v2keywaylens","lines")
    t=defaultdict(list)
    for i in (1,2,3):
        for phase in COURSES:
            for arm in BODY:
                one(t,arm,i,phase,rec["weights"],stamp,port,codec)
    print("FOLDBACK",len(t["sources"]),len(t["verdict"]))
    for k,table in t.items():
        n=1350
        for j in range(0,len(table),n):
            report.output("foldback_"+k+"_%02d.csv"%(1+j//n),table[j:j+n])


if __name__=="__main__":
    emit()
