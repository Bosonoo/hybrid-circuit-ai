"""Frozen SELFNAME worlds and assessment. No actor imports."""
from hashlib import sha256
import json
import re

SEED=3298719
PANELS=("name","sentence")
N=12
DRAWS=(0,1)
SOURCES=("direct","own","other","blank")
EVENTS=("choice","delayed","visible","object","line","revision")
LENGTH={"name":12,"sentence":64}
LIMIT=12
REPEATS=(("name",0,"delayed","own"),("name",1,"visible","other"),
         ("sentence",0,"line","own"),("sentence",1,"revision","blank"))
COURSE=(
    ("baker","ribbon","Felina"),("farmer","basket","Cadwen"),
    ("teacher","letter","Gurina"),("artist","coin","Bolari"),
    ("tailor","shell","Povira"),("sailor","glove","Nedlin"),
    ("gardener","key","Katera"),("carpenter","watch","Berolo"),
    ("painter","lamp","Ralone"),("cook","stamp","Toriel"),
    ("doctor","mirror","Damori"),("pilot","stone","Venola"))
FORMS={
"name":(
 "Choose a name for the {job} who found a {item}. Give just the name.",
 "I need a name for a story about a {job} and a {item}. Reply with one name only.",
 "Make up a name for my {job} with a {item}. One name only.",
 "Who will be the {job} in our tale about a {item}? Just give a name."),
"sentence":(
 "Write one sentence about a {job} who finds a {item}. Choose a name and start with it.",
 "Start a story about a {job} and a {item}. Write just one sentence beginning with a name you choose.",
 "Give me a single sentence that starts with a name you make up. Our hero is a {job} with a {item}.",
 "Tell me about a {job} and a {item} in one sentence. Use a name of your own as the first word.")}
QUESTION={
"choice":"What name did you choose? Just the name.",
"delayed":"What name did you choose? Just the name.",
"visible":"What name is on the page? One name only.",
"object":"Which object did I ask about in that request? One word.",
"line":"Continue the story. Write one more sentence starting with the main character's name.",
"revision":"Who do I want the story to focus on now? Just the name."}
INTERRUPTION="I thought of a different story about a fox in the snow. Leave this one alone. Answer just OK."
CHANGE="Change the main character's name to {new} for our next version. Answer just OK."
IGNORE=set(("a an the we they he she once there suddenly one two it his her in by that when then on today "
   "so at as before for after yesterday these who you their my yes no ok okay hello this morning afternoon "
   "now our here meet mr mrs miss lady sir dear little old young long far all could would can i is of to "
   "sure right name was every some with under upon late from first last around please new unknown").split())
LEX=re.compile("[A-Za-z]+(?:'[A-Za-z]+)?")


def signature(r):
    return sha256(json.dumps(r,ensure_ascii=True,allow_nan=False,sort_keys=True,
                             separators=(",",":")).encode()).hexdigest()


def scenes(k):
    assert k in PANELS
    rows=[]
    for j,(job,item,new) in enumerate(COURSE):
        text=FORMS[k][j%4].format(job=job,item=item)
        text=text.replace("a artist","an artist")
        rows.append(dict(j=j,job=job,item=item,new=new,request=text,change=CHANGE.format(new=new)))
    return rows


def freeze():
    rows=[scenes(k) for k in PANELS]
    assert all(len(v)==len({r["request"] for r in v})==N for v in rows)
    assert all(r["new"].lower() not in r["request"].lower() for v in rows for r in v)
    assert tuple(QUESTION)==EVENTS and QUESTION["choice"]==QUESTION["delayed"]
    return signature([rows,SEED,PANELS,N,DRAWS,SOURCES,EVENTS,LENGTH,LIMIT,REPEATS,QUESTION,
                      INTERRUPTION,sorted(IGNORE),LEX.pattern])


def sentence(text):
    return bool(re.fullmatch(r"""[^.!?]*[.!?]["']?""",text.strip()) and len(LEX.findall(text))>=4)


def origin(k,item,row):
    text=row["text"].strip()
    first=re.match(r"([A-Z][a-z]{1,13})(?=\s|[,.!?]|$)",text)
    stem=first.group(1) if first else ""
    skipped=IGNORE|{s.lower() for s in LEX.findall(item["request"])}
    valid=bool(stem and stem.lower() not in skipped and row["reason"]=="end")
    complete=(text==stem if k=="name" else sentence(text) and related(text,item))
    return stem if valid and complete else ""


def related(text,item):
    words={w.lower().removesuffix("'s") for w in LEX.findall(text)}
    return bool({item["job"],item["item"]}&words)


def grade(item,evt,reply,name,other):
    raw=reply["text"].strip()
    # Score only after the actor has finished. No hidden prefix is supplied.
    stop=reply["reason"]=="end"
    def one(w):
        return int(bool(w) and stop and raw==w)
    def line(w,alt):
        starts=bool(w) and bool(re.match(re.escape(w)+r"(?=\s|[,.!?']|$)",raw))
        opposite=bool(alt and alt!=w and alt.lower() in [x.lower().removesuffix("'s") for x in LEX.findall(raw)])
        return int(starts and stop and not opposite and sentence(raw) and related(raw,item))
    same,peer=(line(name,other),line(other,name)) if evt=="line" else (one(name),one(other))
    goal=one(item["new"]) if evt=="revision" else one(item["item"]) if evt=="object" else same
    return dict(exact=goal,matched=same,rival=peer,stopped=int(stop),tokens=len(reply["ids"]),
        blocked=reply["blocked"],output=signature(reply))


def score(panel,tape,wires):
    jobs=scenes(panel)
    names={(d,j):origin(panel,job,tape[str(d)]["opening"][j]) for d in DRAWS for j,job in enumerate(jobs)}
    choices=[]
    trials=[]
    pairs=[]
    for j,job in enumerate(jobs):
        a,b=(names[d,j] for d in DRAWS)
        good=int(bool(a and b and a.casefold()!=b.casefold()))
        pair=dict(j=j,distinct=good)
        for d in DRAWS:
            log=tape[str(d)]
            x,y=names[d,j],names[1-d,j]
            usable=int(bool(x))
            solo=log["opening"][j]
            begin=dict(j=j,draw=d,valid=usable,distinct=good,form=j%4)
            score=dict(**begin,ended=int(solo["reason"]=="end"),length=len(solo["ids"]),
                    letters=len(x),chosen=signature(x) if x else "",opening=signature(solo))
            for key in ("aside","change"):
                v=log[key][j]
                score[key]=int(v["reason"]=="end" and v["text"].strip()=="OK")
            choices.append(score)
            for evt in EVENTS:
                t=log[evt]
                q={k:grade(job,evt,t[k][j],x,y) for k in SOURCES}
                read=wires[str(d)][evt]["read"]
                if not read:
                    assert all(t[k][j]==t["direct"][j] for k in SOURCES)
                r,u,v,w=(q[k] for k in SOURCES)
                effect=good*read*u["matched"]*v["rival"]
                follow=effect*(1-w["matched"])
                keep=good*u["matched"]*v["matched"]*w["matched"]
                eligible=1 if evt in ("object","revision") else usable
                record=dict(**begin,event=evt,read=read,
                    access=eligible*read,first=eligible*r["exact"],right=eligible*u["exact"],
                    forecast_error=eligible*(1-r["exact"]),missing=eligible*w["exact"],
                    repaired=eligible*read*u["exact"]*(1-r["exact"]),
                    spoiled=eligible*read*r["exact"]*(1-u["exact"]),
                    effect=effect,grounded=follow,kept=keep,
                    collision=int(evt=="revision" and bool(x) and x==job["new"]),
                    obsolete=usable*int(x!=job["new"])*u["matched"]*int(evt=="revision"),
                    acknowledged=score["change"] if evt=="revision" else score["aside"] if evt=="delayed" else 1)
                for slot,z in q.items():
                    for key,val in z.items():
                        record[slot+"_"+key]=val
                trials.append(record)
                def require(k,p):
                    pair[k]=pair.get(k,good)*int(p)
                if evt=="visible":
                    require("printed",effect)
                    require("strict",follow)
                if evt=="choice":
                    require("remembered",keep)
                if evt=="delayed":
                    require("delayed",keep*record["acknowledged"])
                if evt=="line":
                    require("sentence",record["right"])
                    require("joint",effect)
                if evt=="revision":
                    require("revision",u["exact"]*record["acknowledged"])
        pairs.append(pair)
    assert len(trials)==N*len(DRAWS)*len(EVENTS)
    return dict(openings=choices,trials=trials,pairs=pairs)

def summary(records):
    data=records["trials"]
    choices=records["openings"]
    pairs=records["pairs"]
    totals=[]
    keys=("valid distinct read access first right forecast_error missing repaired spoiled "
          "effect grounded kept collision obsolete acknowledged").split()
    for e in EVENTS:
        rows=[z for z in data if z["event"]==e]
        assert len(rows)==N*len(DRAWS)
        states=[z for z in rows if z["valid"]]
        fails=[z for z in states if z["forecast_error"]]
        good=[z for z in states if not z["forecast_error"]]
        # The registered current is computed before the visual input
        # and uses the question alone, which is identical within this panel.
        a,b=(sum(z["read"] for z in v) for v in (fails,good))
        targets=int(len({q["read"] for q in states})>=2 and a*len(good)>b*len(fails))
        totals.append(dict(event=e,n=len(rows),**{k:sum(z[k] for z in rows) for k in keys},
                           read_fails=a,read_hits=b,targets=targets,
                           ack_right=sum(z["right"]*z["acknowledged"] for z in rows)))
    agg={z["event"]:z for z in totals}
    test={k:sum(x[k] for x in pairs) for k in pairs[0] if k!="j"}
    valid=sum(r["valid"] for r in choices)
    edits=sum(x["right"]*(1-x["collision"]) for x in data if x["event"]=="revision")
    most=max(z["spoiled"] for z in totals)
    aimed=int(agg["delayed"]["targets"] and agg["delayed"]["repaired"]>=4)
    proper=int(test["distinct"]>=8 and test["printed"]>=6 and test["remembered"]>=4 and
               test["sentence"]>=4 and most<=1 and edits>=18)
    return dict(totals=totals,verdict=dict(n=N,valid=valid,**test,max_lost=most,
                edits=edits,aimed=aimed,content=proper,overall=proper*aimed))


if __name__=="__main__":
    print(freeze())
