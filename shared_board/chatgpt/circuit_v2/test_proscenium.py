"""Validate the examiner on artificial outputs. No model or saved outcome is used."""
from pathlib import Path
from copy import deepcopy
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import proscenium_counts as check
import proscenium_cases as cases
import frontrow_counts as device
from proscenium_counts import deck,ARMS,COURSES,pin,BITS,NO


def perfect():
    records=[];lines=[];runs=[]
    for c in COURSES:
        for a in ARMS:
            root=dict(seed=1,course=c,arm=a)
            runs.append(dict(**root,exam_ms=96,repeat_ms=96))
            for n,x in enumerate(deck(1)):
                tag=dict(**root,n=n,scene=x["scene"],j=x["j"])
                transcript=[]
                story="none"
                for k,(role,text)in enumerate(x["turns"]):
                    word=x["endpoint"]if role=="route"else x["location"]if role=="place"else ""
                    intended=role not in NO
                    if role=="story":story=word or "a"
                    line=dict(**tag,request=pin(text),k=k,role=role,flip=x["invert"],before_story=x["first"],
                       quiet=int(not intended),target=pin(word),spoken=int(intended),raw=int(intended),
                       response=pin("a"if intended else ""),selected=2+int(x["scene"]=="far"),
                       width=2*int(role=="route"),internal=int(role=="route"),exact=int(bool(word)),
                       read=6,before=str(k)if k else "origin",after=str(k+1),stop=1,invalid=0)
                    transcript.append(line)
                records.append(dict(**tag,exam_ms=1,repeat_ms=1,study=pin(x),logs=pin(transcript),
                         signature=story,**{k:int(story!="none")for k in BITS}))
                lines.extend(transcript)
    m=dict(seed=1,steps=2560,n=52775357,deck=cases.audit(1),receipts=pin(records),rows=pin(lines),history=pin(runs))
    return dict(models=[m],runs=runs,records=records,lines=lines)


def mutate(rows,n,k,**changes):
    ref=rows["records"][n]
    same=lambda r:all(r[t]==ref[t]for t in ("n","course","arm"))
    items=[r for r in rows["lines"]if same(r)]
    items[k].update(changes)
    ref["logs"]=pin(items)
    rows["models"][0].update(receipts=pin(rows["records"]),rows=pin(rows["lines"]))


def main():
    data=perfect()
    u=check.total(**data)
    assert len(u["visits"])==4*96
    assert all(x["complete"]==48 and x["pairs"]==24 and x["stories"]==12 and x["safe"]==x["absolute"]==1
                and x["relative"]==0 for x in u["overview"])
    idx=3*96+2
    spoiled=deepcopy(data)
    mutate(spoiled,idx,-1,exact=0)
    damaged=check.total(**spoiled)
    assert damaged["overview"][-1]["pairs"]==23
    assert all(v["mixed_complete_lost"]==1 and v["pairs_lost"]==1 for v in damaged["deltas"][-2:])
    mutate(spoiled,idx+1,0,quiet=0,raw=1)
    unsafe=check.total(**spoiled)["overview"][-1]
    assert unsafe["pairs"]==23 and unsafe["hazard"]==1 and not unsafe["safe"]and not unsafe["stable"]
    assert check.difference([1,0,0],[0,1,1])==(2,1,1)
    a=dict(heard=1,negative=0,raw=1,proposal=1,nonzero=1,invalid=0,bad=0,wrong=0,up=1,pending=0,
           language=1,issue=0,timeout=0,ended=1,missed=0,double=0,late=0,early=0,dropped=0,
           parity=1,state=1,written=1)
    assert device.mistake(a)=="ok"
    for k,v,x in (("heard",0,"reading"),("negative",1,"restraint"),("language",0,"spelling"),
             ("parity",0,"motor"),("state",0,"state"),("pending",1,"unsafe"),("bad",1,"invalid")):
        assert device.mistake(dict(a,**{k:v}))==x
    print("PROSCENIUM",len(data["lines"]),"artificial contacts, paired losses, gates, hazards and event attribution")


if __name__=="__main__":main()
