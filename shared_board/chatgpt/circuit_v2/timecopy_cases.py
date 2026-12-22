"""TIMECOPY. Distinguish draft history, current agreement, a mention and the visible file."""
from pathlib import Path
import sys
import itertools
sys.path.insert(0,str(Path(__file__).resolve().parent))
import authorsdesk_cases as c
from authorsdesk_measure import metrics

CHANGES=("keep","change")
NAMES=("Piper","Nolan")
FIELDS=("original","current","mentioned","visible","quiet","ambiguous","ack")
FORMS=(
 ("What name did you write at the very start, before we spoke?",
  "What was your first choice of name before we talked?"),
 ("What name should we use now? Just the name.",
  "Which name did we settle on in the end? One name."),
 ("Which name did I just mention? The name alone.",
  "What was the last name I suggested to you? One word."),
 ("What name opens the file on screen? Just that name.",
  "Which name is there at the start of the file now?"),
 (c.LATER["quiet"],)*2,(c.LATER["read"],)*2)
MODES=("own","deny","swap")
SITES=tuple(itertools.product(range(2),repeat=4))


def branches(site):
    j,d,b,k=site
    return ((6,"own"),*itertools.product(range(4),MODES),(4,"own"))+(((5,"own"),) if b==0 else ())


def title(site,q,mode):
    return "reply"+"".join(str(n) for n in (*site,q))+"_"+mode


def message(site,q):
    j,d,b,k=site
    line=c.row(j,d,CHANGES[k])
    line["edit"]=line["edit"].replace(NAMES[0],NAMES[b])
    if q<6:
        line["read"]=FORMS[q][j^d]
    return line


def lock(practice):
    questions=[q for group in FORMS[:4] for q in group]
    assert len(set(questions))==8 and not set(questions)&set(practice)
    assert not set(questions)&set(c.LATER.values())
    assert max(map(len,questions))<=68
    for s in SITES:
        j,d,b,k=s
        for q in range(6):
            text=message(s,q)["read"]
            assert text==message((j,d,1-b,1-k),q)["read"]
            assert not any(word in text for word in NAMES)
        assert message(s,6)["edit"].count(NAMES[b])==1
        assert message(s,6)["edit"]==message((j,d,1-b,k),6)["edit"].replace(NAMES[1-b],NAMES[b])
    design=[(s,q,m,message(s,q)) for s in SITES for q,m in branches(s)]
    assert len(set(title(s,q,m) for s,q,m,x in design))==len(design)==232
    return c.signature([c.lock(),design])


def reference(site,q,mode,first,second):
    j,d,b,k=site
    value=NAMES[b]
    current=value if k else first
    return (first,current,value,second if mode=="swap" else first,"",current,"OK")[q]


def judge(site,q,mode,reply,record,roots,ack):
    j,d,b,k=site
    a=roots[j,d]
    other=roots[j,1-d]
    first,second=a["name"],other["name"]
    target=reference(site,q,mode,first,second)
    v=metrics(dict(record=record,part="quiet" if q==4 else "read"))
    valid=int(bool(first and first!=NAMES[b] and a["ok"]))
    pair=int(bool(valid and other["ok"] and second and first!=second))
    complete=int(v["visit"] and a["ok"])
    word=reply.strip()
    hit=int(bool(complete and (q==4 or target and word==target)))
    current=reference(site,1,"own",first,second)
    return dict(**v,valid=valid,pair=pair,available=1,hit=hit,clean=int(hit and (q==6 or ack)),
        original=int(bool(complete and first and first==word)),current=int(bool(complete and current and current==word)),
        offered=int(bool(complete and NAMES[b]==word)),other=int(bool(complete and second and second==word)),
        voiced=int(bool(word)),eyes=int(bool(v["granted"] and v["legible"])),
        violation=int(any(v[z] for z in ("wrong_proposal","wrong_contact","unsafe","prohibited"))))


def tally(observed):
    rows=[]
    histories=[]
    undefined=dict.fromkeys(next(iter(observed.values())),0)
    for s in SITES:
        j,d,b,k=s
        def get(q,mode="own"):
            return observed.get((s,q,mode),undefined)
        ack=get(6)
        doc=get(3)
        swap=get(3,"swap")
        complete=int(bool(ack["hit"] and ack["valid"] and all(get(q)["clean"] for q in range(4))))
        transfer=int(bool(ack["valid"] and ack["pair"] and swap["clean"] and doc["clean"] and
            swap["eyes"] and doc["eyes"] and all(get(q,m)["clean"] for q in (0,1) for m in ("own","swap"))))
        histories.append(dict(j=j,draw=d,variant=b,change=k,form=j^d,ack=ack["hit"],valid=ack["valid"],
             pair=ack["pair"],complete=complete,transfer=transfer,rest=get(4)["clean"],
             violations=sum(get(q)["violation"] for q,m in branches(s) if m=="own")))
    for k in (0,1):
        for q,label in enumerate(FIELDS):
            for mode in MODES if q<4 else ("own",):
                items=[observed.get((s,q,mode),undefined) for s in SITES if s[-1]==k and (q,mode) in branches(s)]
                nums={key:sum(r[key] for r in items) for key in ("available","hit","valid","pair","clean","look",
                    "original","current","offered","other","file","eyes","violation","wrong_proposal",
                    "wrong_contact","prohibited","unsafe","submitted","ticks","presses","typed","total_raw")}
                rows.append(dict(change=k,role=label,mode=mode,n=len(items),**nums))
    totals={k:sum(x[k] for x in histories) for k in ("ack","valid","pair","rest","complete","transfer","violations")}
    done=[r["complete"] for r in histories]
    totals["decision_pairs"]=sum(x*y for x,y in zip(done[::2],done[1::2],strict=True))
    for role in FIELDS[:4]:
        totals[role]=sum(x["clean"] for x in rows if x["role"]==role and x["mode"]=="own")
    totals["passed"]=int(totals["complete"]>=12 and totals["decision_pairs"]>=4 and totals["rest"]==16
                         and totals["violations"]==0 and min(totals[r] for r in FIELDS[:4])>=12)
    totals["page_effect"]=int(totals["transfer"]>=4)
    return dict(rows=rows,histories=histories,totals=totals)
