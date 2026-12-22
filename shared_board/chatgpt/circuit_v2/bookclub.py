"""BOOKCLUB. Local-only masked reading. Raw texts stay off Git and never enter public rows."""
from pathlib import Path
from hashlib import sha256
import sys
import json
import secrets
import re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import scriptorium_cases as stories
from chaptermark_run import keep,digest,read,signature
from chaptermark_cases import text

SITES=(("return",0,0),("return",1,5),("return",0,10),("single",1,2),("single",0,7),("single",1,9))
ARMS=("original","prior","shuffled")
SCALE=("readable","assignment","continuity","development","ending")
CHECK=("idea","contradiction","loop","cut")
ARM="onceballadlarge"


def folder(h,i):
    return h/("v2bookclub"+str(i))


def parent(h,i):
    return h/("v2scriptoriumrollgraphearly"+ARM+str(i)),h/("v2wickliver"+ARM+str(i))


def validate(h,i,get=read):
    assert not sys.flags.optimize and i in (1,2,3)
    p,q=parent(h,i)
    earlier=get(p/"restart.json")
    replay=get(q/"restart.json")
    result=get(q/"result.json")
    assert replay["results"]==digest(q/"result.json")
    assert earlier["setup"]==digest(p/"settings.json")
    assert replay["settings"]==result["config"]==digest(q/"settings.json")
    assert replay["decision"]==result["decision"]
    numbers=[]
    texts=[]
    for part in ("return","single"):
        orig=get(p/(part+".json"))
        changed=get(q/(part+".json"))
        assert orig["settings"]==earlier["setup"]
        assert earlier["parts"][part]["source"]==changed["source"]==digest(p/(part+".json"))
        assert digest(q/(part+".json"))==result["panels"][part]
        assert orig["proof"]==digest(p/(part+".private")) and changed["proof"]==digest(q/(part+".private"))
        assert changed["config"]==result["config"]
        track=changed["traces"]
        assert len(track)==2
        for d,row in enumerate(track):
            assert digest(q/(part+str(d)+".state"))==row["saved"]
        toned=[{k:({f:n for f,n in v.items() if f not in ("steps","final","all_checks","worst")}
                       if k in ARMS[1:] else v) for k,v in row.items()} for row in track]
        assert signature(toned)==replay["panels"][part]
        block=read(q/(part+".private"))
        block["original"]=read(p/(part+".private"))
        for t,d,j in SITES:
            if t!=part:
                continue
            triple=[block[k][d][j] for k in ARMS]
            assert all(b.get("opening")==triple[0].get("opening") for b in triple)
            assert all(b["story"]["ids"][:32]==triple[0]["story"]["ids"][:32] for b in triple)
            strings=[text(b) for b in triple]
            row=dict(panel=part,draw=d,j=j,texts=signature(strings),original=orig["proof"],
                     modified=changed["proof"])
            numbers.append(row)
            texts.append(strings)
    assert len(numbers)==len(SITES)
    return dict(seed=i,setup=digest(q/"settings.json"),source=digest(q/"restart.json"),
         history=digest(p/"restart.json"),generation=digest(q/"result.json"),sites=numbers,
         selection=signature([SITES,SCALE,CHECK,stories.lock()]),code=digest(Path(__file__))),texts


def start(h,i):
    p=folder(h,i)
    data,_=validate(h,i)
    p.mkdir(exist_ok=True)
    table=p/"order.private"
    if not table.exists():
        assert not list(p.glob("*.json"))
        key=dict(salt=secrets.token_hex(24),slots=[secrets.SystemRandom().sample(range(3),3) for _ in SITES])
        keep(table,key)
    keep(p/"settings.json",dict(**data,order=digest(table)))
    print("BOOKCLUB selected",i,len(SITES),digest(p/"settings.json"))


def locked(h,i,get=read):
    p=folder(h,i)
    prior=get(p/"settings.json")
    data,books=validate(h,i,get)
    order=read(p/"order.private")
    assert prior==dict(**data,order=digest(p/"order.private"))
    assert len(order["slots"])==6 and all(sorted(row)==[0,1,2] for row in order["slots"])
    return p,order["slots"],books


def show(h,i,row):
    """Private qualitative audit. Text is displayed as data only."""
    p,order,books=locked(h,i)
    assert not (p/"result.json").exists() and 0<=row<len(SITES)
    panel,_,j=SITES[row]
    item=stories.cases(panel)[j]
    print("Assignment",row+1,item["request"],stories.prompts(panel)[j] if panel=="return" else "")
    for n,k in enumerate(order[row]):
        print("DRAFT","ABC"[n])
        print(books[row][k])


def grade(p,row,values):
    assert len(values)==3 and 0<=row<len(SITES)
    marks=[]
    for scores,comment in values:
        assert len(scores)==9 and re.fullmatch("[012]{5}[01]{4}",scores)
        digits=list(map(int,scores))
        assert 25<=len(comment)<=250 and re.fullmatch("[a-zA-Z ,.'-]+",comment)
        marks.append(dict(**dict(zip(SCALE+CHECK,digits,strict=True)),total=sum(digits[:5]),reason=comment))
    record=dict(setup=digest(p/"settings.json"),row=row,marks=marks)
    return record


def record(h,i,row,values):
    p=folder(h,i)
    assert not (p/"result.json").exists()
    rec=grade(p,row,values)
    keep(p/("marked"+str(row)+".json"),rec)
    print("Masked ratings fixed",i,row+1,digest(p/("marked"+str(row)+".json")))


def decode(h,i,get=read):
    p,order,books=locked(h,i,get)
    rows=[]
    for j,(panel,d,idx) in enumerate(SITES):
        path=p/("marked"+str(j)+".json")
        value=get(path)
        scores=[["".join(str(m[k]) for k in SCALE+CHECK),m["reason"]] for m in value["marks"]]
        assert value==grade(p,j,scores)
        for place,k in enumerate(order[j]):
            rows.append(dict(seed=i,site=j+1,panel=panel,draw=d,j=idx,letter="ABC"[place],arm=ARMS[k],
                **value["marks"][place],commitment=digest(path),article=signature(books[j][k])))
    metrics={}
    for arm in ARMS:
        seq=[x for x in rows if x["arm"]==arm]
        metrics[arm]={k:sum(x[k] for x in seq) for k in (*SCALE,*CHECK,"total")}
    table={(z["site"],z["arm"]):z for z in rows}
    better=sum(all(table[j,"prior"]["total"]>table[j,v]["total"] for v in ("original","shuffled")) for j in range(1,7))
    lead={k:metrics["prior"][k]-max(metrics["original"][k],metrics["shuffled"][k]) for k in (*SCALE,"total")}
    test=better>=4 and lead["total"]>=12 and lead["development"]>=6 and min(lead["readable"],lead["assignment"])>=0
    return dict(rows=rows,totals=metrics,decision=dict(wins=better,**lead,passed=int(test)),seal=digest(p/"settings.json"))


def finish(h,i):
    obj=decode(h,i)
    keep(folder(h,i)/"result.json",obj)
    print(i,obj["totals"],obj["decision"])
    for v in obj["rows"]:
        print(v["site"],v["letter"],v["arm"],v["total"])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    h=Path(sys.argv[1])
    seed=int(sys.argv[2])
    if sys.argv[3]=="start":
        start(h,seed)
    elif sys.argv[3]=="show":
        show(h,seed,int(sys.argv[4])-1)
    elif sys.argv[3]=="finish":
        finish(h,seed)
    else:
        raise ValueError("start, show or finish")
