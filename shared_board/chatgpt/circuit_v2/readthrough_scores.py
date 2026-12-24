"""READTHROUGH. Verify the original rubric and mask before revealing labels."""
from pathlib import Path
import sys
import csv
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import readthrough_cases as c
import report
from test_readthrough_public import analyse
from test_education_public import table,key
from tokenizers import Tokenizer

def read(p):
    return report.read(p)


def sha(p):
    return report.FILES[p.as_posix()]


def collect(t,i,bundle,tok,receipts):
    d=c.location(Path(),i,bundle)
    here=report.DATA/d
    if not (here/"lock.json").is_file():return
    ready=(here/"review.json").is_file()
    bind=read(d/"lock.json")
    sheet=read(d/"sheet.json")
    assert sha(d/"lock.json")==c.balance.digest(here/"lock.json")
    assert bind["sheet"]==c.stamp(sheet) and bind["script"]==c.balance.digest(Path(c.__file__))
    assert (bind["version"],bind["seed"],bind["bundle"])==(c.VER,i,bundle)
    arms=c.FIRST if bundle=="first" else c.LATE
    n=len(sheet)
    assert n==len(bind["items"])==10*len(arms)and sorted(bind["shuffle"])==list(range(n))
    t["sessions"].append(dict(seed=i,stage=bundle,count=n,locked=sha(d/"lock.json"),
                        sheet=sha(d/"sheet.json"),complete=int(ready),reader=bind["script"]))
    if not ready:return
    summary=read(d/"review.json")
    pool=[r for a in arms for r in c.load(report.DATA,i,a,bundle,tok)]
    mask=bind["shuffle"]
    assert [pool[j].pop("sheet")for j in mask]==sheet and [pool[j]for j in mask]==bind["items"]
    marks=[]
    # Do not publish reading order, drafts, names, prompts or private notes.
    for j,u in enumerate(bind["items"]):
        p=d/f"mark{j}.json"
        mark=read(p)
        assert mark["card"]==c.stamp(sheet[j])and mark["j"]==j and c.valid(mark["mark"])
        marks.append(mark["mark"])
        u["grade"]=mark["mark"]
        u["signed"]=sha(p)
        u["closed"]=int(sheet[j]["closed"])
        u["empty"]=int(not sheet[j]["story"].strip())
    assert summary==dict(rubric=c.VER,cards=bind["sheet"],checks=c.stamp(marks),count=n)
    for q in sorted(bind["items"],key=lambda x:(x["arm"],x["case"])):
        a,n=q["arm"],q["step"]
        z=receipts[i,a,n]
        assert z["source"]==q["source"]and z["writer"]==q["writer"]
        verdict,fault=q["grade"].split("-")
        r,h,k,f,g=map(int,verdict)
        assert not f or q["closed"]
        t["cards"].append(dict(seed=i,stage=bundle,arm=a,step=n,case=q["case"],evidence=q["receipt"],
                   proof=q["signed"],review=sha(d/"review.json"),source=z["source"],writer=z["writer"],
                   read=r,consistent=h,cause=k,finish=f,detail=g,complete=r*h*k*f,
                   closed=q["closed"],empty=q["empty"],fault=fault))


def emit():
    t=defaultdict(list)
    tok=Tokenizer.from_file(str(report.DATA/"v2books/edition1/alphabet.json"))
    refs={key(u):u for u in table("exams")}
    for i in (1,2,3):
        for b in ("first","ends"):collect(t,i,b,tok,refs)
    analyse(t)
    for tag,v in t.items():
        if v:report.output("readthrough_"+tag+"_001.csv",v)
    print("READTHROUGH",len(t["sessions"]),len(t["cards"]),len(t["totals"]))


if __name__=="__main__":emit()
