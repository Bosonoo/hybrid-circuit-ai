"""THROUGHLINE. What was present early and what remained late? No trained models."""
from collections import defaultdict
from pathlib import Path
import hashlib
import csv
import json
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import scriptorium_cases as task
from midstream_cases import clean,first
from proseline_scores import read,tag

MEASURES=("first","hundred","total","late")
OFFSETS=(0,4)
COURSES=("prior","early","open")


def measure(doc,assignment,cases,name,offset):
    intro=doc.get("opening",{}).get("text","")
    story=doc["story"]["text"]
    tokens=clean(story)
    text=clean(intro+" "+story)
    opening=clean(intro if "opening" in doc else first(story))
    job=assignment["job"]
    item=assignment["item"]
    other_jobs={r["job"] for r in cases}-{job}
    other_items={r["item"] for r in cases}-{item}
    row=dict(shift=offset,length=len(tokens),submitted=int(doc["story"]["reason"]=="end"),
             beyond=int(len(tokens)>900),long=int(len(tokens)>=1200),named=int(bool(name)))
    for key,block in zip(MEASURES,(opening,text[:100],text,tokens[900:]),strict=True):
        seen=set(block)
        a=job in seen
        b=item in seen
        fields=dict(job=a,item=b,both=a and b,original=bool(name and name.casefold() in seen),
                    other_job=bool(other_jobs&seen),other_item=bool(other_items&seen))
        row.update({key+"_"+k:int(v) for k,v in fields.items()})
    present=row["hundred_both"]*row["beyond"]
    row.update(eligible=present,retained=present*row["late_item"],
             late_new=int(row["late_item"] and not row["hundred_item"]),
             finished=present*row["submitted"]*row["long"])
    return row


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def source(meta):
    a,i,c,e=tag(meta)
    d=meta["part"]
    assert c in COURSES and d in task.PANEL and i in (1,2,3) and a in task.PARENTS
    assert e in ("graph","cpu","eager")
    p=Path("v2scriptoriumroll"+e+c+a+str(i))
    path=report.DATA/p
    receipt=report.read(p/"restart.json")
    info=report.read(p/"settings.json")
    event=report.read(p/(d+".json"))
    assert sha(path/"restart.json")==meta["restart"]
    assert receipt["setup"]==sha(path/"settings.json")==event["settings"]
    assert receipt["parts"][d]==dict(source=sha(path/(d+".json")),
                matches=[task.signature(v["witness"]) for v in event["replay"]])
    assert info["hold"]==task.lock() and event["part"]==d
    private=path/(d+".private")
    assert sha(private)==event["proof"]
    books=json.loads(private.read_bytes())
    items,counts=task.audit(d,books)
    assert task.signature(items)==event["items"] and counts==event["score"]
    for k in ("n","any_job","any_item","late_item","long_done","role","ready","complete"):
        assert int(meta[k])==counts[k]
    return books,items,event


def rows():
    seen=set()
    for m in read(report.HERE/"metrics","panels"):
        if m["restarted"]!="1" or m["part"] not in task.PANEL:
            continue
        a,i,c,e=tag(m)
        d=m["part"]
        assert (a,i,c,e,d) not in seen
        seen.add((a,i,c,e,d))
        books,items,event=source(m)
        tasks=task.cases(d)
        assert len(tasks)==12
        for draw,data in enumerate(books):
            for j,doc in enumerate(data):
                mark=items[draw*12+j]
                assert (mark["j"],mark["draw"])==(j,draw)
                own=task.named(d,tasks[j],doc)
                for offset in OFFSETS:
                    other=tasks[(j+offset)%12]
                    if offset:
                        assert other["job"]!=tasks[j]["job"] and other["item"]!=tasks[j]["item"]
                    x=measure(doc,other,tasks,own,offset)
                    if not offset:
                        for l,r in (("total_job","any_job"),("total_item","any_item"),("length","words"),
                                    ("late_item","late_item"),("named","valid"),("submitted","stopped")):
                            assert x[l]==mark[r]
                    yield dict(actor=a,seed=i,course=c,engine=e,panel=d,draw=draw,j=j,
                         **x,grade=event["items"],proof=event["proof"],restart=m["restart"])


def count(data):
    keys=("actor","seed","course","engine","panel","shift")
    groups=defaultdict(list)
    for v in data:
        groups[tuple(v[k] for k in keys)].append(v)
    stats=[]
    lookup={}
    for group,blocks in sorted(groups.items()):
        assert len(blocks)==24 and {(v["draw"],v["j"]) for v in blocks}=={
                      (t,j) for j in range(12) for t in range(2)}
        sums={k:sum(int(v[k]) for v in blocks) for k in blocks[0]
                   if k not in (*keys,"draw","j","grade","proof","restart")}
        assert sums["retained"]<=sums["eligible"]<=sums["beyond"]
        both=sum(all(int(v["hundred_both"]) for v in blocks if int(v["j"])==j) for j in range(12))
        lookup[group]=sums
        stats.append(dict(zip(keys,group),n=len(blocks),both_draws=both,**sums))
    decisions=[]
    for q in sorted({k[:4] for k in lookup}):
        x=lookup[q+("single",0)]
        y=lookup[q+("return",0)]
        rival=lookup[q+("single",4)]
        dif=x["hundred_both"]-rival["hundred_both"]
        compared=y["hundred_both"]-x["hundred_both"]
        decisions.append(dict(zip(keys[:4],q),single=x["hundred_both"],rotated=rival["hundred_both"],
                    two_turn=y["hundred_both"],usable=x["eligible"],returned=x["retained"],gap=dif,
                    opening=int(x["hundred_both"]<18),later=int(x["eligible"]>=6 and
                    2*x["retained"]<x["eligible"]),sensitive=int(dif>=8),first_gain=compared))
    return stats,decisions


def emit():
    all_rows=list(rows())
    stats,decisions=count(all_rows)
    for j in range(0,len(all_rows),1200):
        report.output("throughline_detail_%02d.csv"%(j//1200+1),all_rows[j:j+1200])
    report.output("throughline_counts.csv",stats)
    report.output("throughline_decision.csv",decisions)
    print("THROUGHLINE",len(all_rows),len(stats),len(decisions))
    for r in decisions:
        if r["course"]=="early":
            print(r["actor"],r["seed"],*[r[k] for k in ("single","rotated","two_turn","usable","returned")])


def recount():
    root=report.HERE/"metrics"
    def load(p):
        with p.open(encoding="utf-8-sig",newline="") as f:
            return list(csv.DictReader(f))
    data=[row for p in sorted(root.glob("throughline_detail_*.csv")) for row in load(p)]
    assert data
    for r in data:
        for k in ('shift','seed','draw','j'):
            r[k]=int(r[k])
    stats,decisions=count(data)
    for name,values in (("counts",stats),("decision",decisions)):
        old=load(root/("throughline_"+name+".csv"))
        assert old==[{k:str(v) for k,v in item.items()} for item in values]
    return len(data),len(stats),len(decisions)


if __name__=="__main__":
    if "--check" not in sys.argv:
        emit()
    print("Recount",*recount())
