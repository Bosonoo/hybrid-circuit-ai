"""CASTLIST. Verify SCRIPTORIUM drafts and count opportunities before putting a gate in the loop."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import scriptorium_roll_scores as old
from castlist_cases import classify,CUTS
from verso_cases import NAMES


def aggregate(rows):
    useful="valid distinct after list_start inside_start both list_recall inside_recall own_start own_end missed_inside different_end"
    scores={k:sum(x[k] for x in rows) for k in useful.split()}
    for cut in CUTS:
        scores["over"+str(cut)]=sum(x["words"]>cut for x in rows)
        for tag in ("same","list","other"):
            for pos in ("","_in"):
                k=tag+pos+str(cut)
                scores[k]=sum(x["distinct"]*int(x[k]>0) for x in rows)
    assert scores["list_start"]==scores["list32"] and scores["inside_start"]==scores["list_in32"]
    return dict(n=len(rows),**scores)


def series(h,a,i,k,codec,t):
    p=old.run.folder(h,a,i,k,"graph")
    if not (p/"settings.json").is_file():
        return
    cfg=old.take(p/"settings.json")
    assert cfg["hold"]==old.lock() and cfg["alphabet"]==old.digest(h/"v2books/edition1/alphabet.json")
    restart=int((p/"restart.json").is_file())
    if restart:
        assert old.take(p/"restart.json")==old.proof(p,k,old.take)
    receipt=old.signature([list(CUTS),sorted(set(NAMES)),
            old.digest(Path(__file__).with_name("castlist_cases.py")),old.digest(Path(__file__))])
    tag=dict(actor=a,seed=i,course=k)
    for v in old.PANEL:
        if not (p/(v+".json")).is_file():
            continue
        docs,items,r=old.verify(p,v,old.take)
        old.checks(docs,codec,v)
        tasks=old.cases(v)
        names=[[old.named(v,t,b) for t,b in zip(tasks,draw,strict=True)] for draw in docs]
        rows=[]
        for d,bs in enumerate(docs):
            for j,b in enumerate(bs):
                name=names[d][j]
                x=classify(name,names[1-d][j],b["story"]["text"],set(NAMES),old.exact(b["name"],name))
                assert x["distinct"]==items[d*old.N+j]["different"]
                row=dict(**tag,panel=v,draw=d,j=j,ended=int(b["story"]["reason"]=="end"),
                         **x,proof=old.signature(b))
                rows.append(row)
        t["items"].extend(rows)
        t["panels"].append(dict(**tag,panel=v,restart=restart,**aggregate(rows),seal=receipt,
               packets=r["proof"],source=old.digest(p/(v+".json"))))


def evidence():
    t=defaultdict(list)
    codec=old.Tokenizer.from_file(str(old.H/"v2books/edition1/alphabet.json"))
    for i in (1,2,3):
        for a in old.PARENTS:
            for k in old.CONDITIONS:
                series(old.H,a,i,k,codec,t)
    return t


def emit():
    t=evidence()
    for k,rows in t.items():
        for j in range(0,len(rows),600):
            report.output("castlist_"+k+"_%02d.csv"%(1+j//600),rows[j:j+600])
    print("CASTLIST",len(t["panels"]),len(t["items"]))


if __name__=="__main__":
    emit()
