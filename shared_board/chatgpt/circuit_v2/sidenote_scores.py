"""SIDENOTE. Check the wrong word in earlier paired drafts. No replay, raw text stays local."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from draftmark_scores import panel,where,GROUPS,STORIES
from spindle_cases import works,IDEAS,STRINGS,REPLIES
from orchard_cases import extra,PROMPTS
from carbon_cases import clean,terms


BODIES=("barebriefbase","bareequalres","bareballadlarge","onceballadlarge")
PATHS=("change","sham","agree")
WINDOWS=("whole","opening","ending","head200","tail200")


def masked_words(item,answers,k,path):
    prompts=STRINGS if k in IDEAS else PROMPTS
    seq=[item[k.removeprefix("x")],item[path],*prompts]
    seq.extend(answers[m]["text"] for m in ("item","job",path+"_ack",path+"_prop"))
    return set(terms(" ".join(seq)))


def matches(x,y,w,allowed):
    width=min(len(x),len(y),100)
    ok=min(len(x),len(y))>=200
    def mark(a,b,available):
        if not w or not allowed or not available:
            return -1
        return int(w in a)+2*int(w in b)
    return dict(span=width,whole=mark(x,y,True),opening=mark(x[:width],y[:width],width>0),
                ending=mark(x[-width:],y[-width:],width>0),head200=mark(x[:100],y[:100],ok),
                tail200=mark(x[-100:],y[-100:],ok))


def one(words,peer,w,want,blocked,other):
    good=int(w==want)
    wrong=int(bool(w) and w!=want)
    same=bool(w and w==other)
    allowed=wrong and len(w)>=4 and w not in blocked
    return dict(nwords=len(words),partner=len(peer),exact=good,wrong=wrong,agree=int(same),
                excluded=int(wrong and not allowed),eligible=int(allowed),
                **matches(words,peer,w,allowed))


def cases(block,task):
    items=list((works if task in IDEAS else extra)())
    assert len(block)==len(items)==12
    docs=[terms(s["draft"]["text"]) for s in block]
    blanks=[{p:masked_words(item,s,task,p) for p in PATHS[:2]}
            for item,s in zip(items,block,strict=True)]
    out=[]
    for j,(item,r) in enumerate(zip(items,block,strict=True)):
        t=j^1
        assert item["name"]==items[t]["name"] and item["obj"]==items[t]["alt"]
        assert item["job"]==items[t]["job"] and set(r)=={"draft",*REPLIES}
        a,b=(clean(r,p+"_name") for p in PATHS[:2])
        for path in PATHS:
            w,v=(a,b) if path=="change" else (b,a) if path=="sham" else (a if a==b else "",b)
            sources=(path,) if path!="agree" else PATHS[:2]
            blocked=set().union(*(blanks[i][q] for i in (j,t) for q in sources))
            out.append(dict(j=j,path=path,**one(docs[j],docs[t],w,item["name"].lower(),blocked,v)))
    return out


def summarize(group):
    row=dict(n=len(group))
    for k in ("exact","wrong","agree","excluded","eligible"):
        row[k]=sum(r[k] for r in group)
    for k in WINDOWS:
        counts=[sum(r[k]==j for r in group) for j in range(4)]
        row[k+"_n"]=sum(counts)
        for suffix,count in zip(("neither","own","other","both"),counts,strict=True):
            row[k+"_"+suffix]=count
    row["above"]=int(row["ending_own"]>row["ending_other"])
    return row


def audit(folder,task):
    receipt=folder/(task+".json")
    if not (report.DATA/receipt).exists():
        return None
    raw=(report.DATA/folder/(task+".private")).read_bytes()
    meta=report.read(receipt)
    assert sha256(raw).hexdigest()==meta["sha256"] and meta["mode"]==task
    assert meta["config"]==sha256((report.DATA/folder/"settings.json").read_bytes()).hexdigest()
    records=json.loads(raw)
    _,_,verified=panel(records,meta["rows"],task)
    assert verified["stories"]==len(records)==12
    return records,meta["sha256"]


def emit():
    details,panels=[],[]
    index=defaultdict(list)
    for phase in GROUPS:
        for body in BODIES:
            for seed in (1,2,3):
                for task in STORIES:
                    key=Path(where(phase,task)+body+str(seed))
                    got=audit(key,task)
                    if got is None:
                        continue
                    records,source=got
                    rows=cases(records,task)
                    tag=dict(course=phase,arm=body,seed=seed,task=task)
                    details.extend(dict(**tag,**r) for r in rows)
                    for path in PATHS:
                        block=[r for r in rows if r["path"]==path]
                        panels.append(dict(**tag,path=path,source=source,**summarize(block)))
                        index[(phase,body,seed,task.removeprefix("x"),path)].extend(block)
    if not details:
        return
    pool=[]
    for (phase,body,seed,size,path),rows in index.items():
        if len(rows)!=24:
            continue
        pool.append(dict(course=phase,arm=body,seed=seed,request=size,path=path,**summarize(rows)))
    print("SIDENOTE",len(panels)//3,"panels",len(details)//3,"manuscripts",len(pool),"two-set rows")
    for start in range(0,len(details),2600):
        report.output(f"sidenote_cases_{1+start//2600:02}.csv",details[start:start+2600])
    report.output("sidenote_panels.csv",panels)
    if pool:
        report.output("sidenote_totals.csv",pool)


if __name__=="__main__":
    emit()
