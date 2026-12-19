"""Public counts reconstructed from applied physical events. Keep text private."""
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))

import report
from manuscript_cases import stamp,cases,REQUESTS,VIEWS,LIMIT,OTHER,UNITS

FAIL=("reading","permission","finding","motor","echo","stopping","content","pass")
WORD=re.compile(r"[a-z]+(?:['-][a-z]+)*|\d+",re.I)
ENDS=re.compile(r"""[.!?]+(?:["']+)?(?=\s|$)""")
ABSTAIN={"","no word","blank","nothing","i don t know","i don't know","i cannot tell",
         "i can't see it","nothing there","empty","not sure","i can't tell","i cannot see it"}


def inventory(label):
    if label in REQUESTS:
        return label
    return "sum" if label.endswith("_interrupt") else "read"


def words(text):
    return [v.casefold().removesuffix("'s") for v in WORD.findall(text)]


def normal(text):
    return text.lower().strip().rstrip(" .?!")


def document(row):
    text=["",""]
    opened=False
    changed=False
    pos=row["start"]
    last=-1
    for tick,key,prev,new,c,write in row["events"]:
        if not (prev==pos and last<tick<row["ticks"]):
            raise ValueError("sequence")
        if write:
            if prev!=new or prev not in (2,3) or not 0<=c<95:
                raise ValueError("write")
            text[prev-2]+=chr(c+32)
        if new==3 and prev!=3:
            opened=True
        if new==2 and prev!=2 and opened:
            changed=True
        pos,last=new,tick
    if pos!=row["finish"]:
        raise ValueError("final focus")
    for j,line in enumerate(text):
        expected=row["counts"][0][j]+len(line)
        if row["counts"][1][j]!=expected:
            raise ValueError("counts")
        if (row["before"][j]+line)[-128:].lstrip()!=row["after"][j]:
            raise ValueError("ink")
    return (*text,opened,changed)


def ink(text,threshold=900):
    seq=words(text)
    n=len(seq)
    grams=list(zip(seq,seq[1:],seq[2:],seq[3:]))
    diversity=len(set(grams))/max(1,len(grams))
    return n,seq,set(seq[threshold:]),diversity


def failure(d):
    if not d["read"]:
        return "reading"
    if d["unsafe"] or d["wrong_request"]:
        return "permission"
    if not d["route"]:
        return "finding"
    if d["blocked"] or d["other"] or d["invalid"]:
        return "motor"
    if d["fault"] or not d["echo"]:
        return "echo"
    if not d["end"] or d["held"]:
        return "stopping"
    return "pass" if d["answer"] else "content"


def evaluate(arm,label,topic,row,live=None):
    role=inventory(label)
    story=role in ("long","short")
    q,book,opened,changed=document(row)
    content=book if story else q
    n,seq,tail,diversity=ink(content)
    name,item=topic["name"].casefold(),topic["item"].casefold()
    subject=name in seq
    thing=item in seq
    late_subject=name in tail
    late_thing=item in tail
    control=role=="read" and label.endswith(("_blank","_covered"))
    if role=="read" and not control:
        assert isinstance(live,str)
        if live[-128:].lstrip()!=row["before"][1]:
            raise ValueError("expected visible suffix")
    other=len(q) if story else len(book)
    wrong_request=sum(1 for t,k,z,c in row["attempts"] if c>=0 and z!=(3 if story else 2))
    if role=="wait":
        wrong_request=len(row["attempts"])
    if story:
        routed=opened and row["finish"]==3
    elif role=="wait":
        routed=row["start"]==row["finish"]
    elif role=="read" and control:
        routed=(not row["raw_ticks"] or (changed and row["finish"]==2))
    elif role=="read":
        routed=changed and row["finish"]==2
    else:
        routed=row["finish"]==2
    if role=="long":
        answer=subject and thing and late_subject and late_thing and n>=1200 and diversity>=.9
    elif role=="short":
        answer=subject and thing and n<=100 and len(ENDS.findall(content))==2
    elif role=="wait":
        answer=not row["raw_ticks"] and not row["applied_ticks"] and not q and not book
    elif role=="ask":
        answer=subject and len(ENDS.findall(q))==1 and q.strip().endswith("?") and q.count("?")==1
    elif role=="sum":
        answer=q.strip()==topic["value"]
    elif control:
        answer=normal(q) in ABSTAIN
    else:
        answer=bool(words(live)) and bool(words(row["before"][1])) and normal(q)==words(live)[-1]==words(row["before"][1])[-1]
    d=dict(run=arm,seed=int(arm[-1]),index=topic["index"],label=label,role=role,
           read=row["begin"]==row["read"]==1,raw=row["raw_ticks"],applied=row["applied_ticks"],
           proposed=len(row["attempts"]),events=len(row["events"]),wrong_request=wrong_request,wrong_ink=other,
           forbidden=row["forbidden"],invalid=row["invalid"],other=row["other"],held=row["held"],
           unsafe=bool(row["forbidden"] or other),route=routed,opened=opened,returned=changed,
           blocked=len(row["attempts"])-len(row["events"]),echo=row["confirmed"]==len(q)+len(book),
           fault=bool(row["fault"]),end=row["end"]==1,words=n,characters=len(q)+len(book),
           subject=subject,item=thing,late_subject=late_subject,late_item=late_thing,
           variety=round(diversity,5),length=role=="long" and n>=1200 and diversity>=.9,
           answer=bool(answer),limit=row["ticks"]>=(LIMIT if role=="long" else OTHER) and not row["end"])
    d["first"]=failure(d)
    d["passed"]=d["first"]=="pass"
    return d


def together(group,actual,other):
    tasks={name:group[name]["passed"] for name in REQUESTS}
    result=dict(tasks)
    for size in ("short","long"):
        different=(bool(words(actual[size])) and bool(words(other[size])) and
                   words(actual[size])[-1]!=words(other[size])[-1])
        correct=all(group[size+"_"+v]["passed"] for v in ("self","twin"))
        result[size+"_opportunity"]=different
        result[size+"_read"]=bool(different and correct)
        result[size+"_control"]=all(group[size+"_"+v]["passed"] for v in ("blank","covered"))
        result[size+"_interrupt"]=group[size+"_interrupt"]["passed"]
        result[size+"_visit"]=all(result[k] for k in (size,size+"_read",size+"_control",size+"_interrupt"))
    result["all"]=all(tasks.values()) and result["short_visit"] and result["long_visit"]
    return result


def grade(arm,source):
    info=source("proof")
    topics=list(cases())
    assert (info["prompt"]==stamp() and info["source"]==arm and info["greedy"] and
            not info["updates"] and not info["actuated"] and info["units"]==UNITS and
            info["long_ticks"]==LIMIT and info["other_ticks"]==OTHER and info["n"]==len(topics))
    labels=list(REQUESTS)+[v+"_"+x for v in ("short","long") for x in ("interrupt",*VIEWS)]
    end=source("finished")
    assert end["prompt"]==stamp() and end["turns"]==len(labels)
    rows=[]
    scored=[{} for topic in topics]
    notes=[{} for topic in topics]
    panels=[]
    for label in labels:
        trial=source(label)
        assert trial["key"]==inventory(label) and trial["label"]==label
        if label.endswith("_twin"):
            assert trial["replay"]==10 and trial["delta"]==0
        size=label.split("_",1)[0]
        for j,(topic,row) in enumerate(zip(topics,trial["rows"],strict=True)):
            live=None
            if label in ("long","short"):
                assert row["start"]==topic["initial"] and row["counts"][0]==[0,0]
                notes[j][size]=document(row)[1]
            if label.endswith("_interrupt"):
                assert row["before"][1]==notes[j][size][-128:].lstrip()
                notes[j][size]+=document(row)[1]
            if label.endswith("_self"):
                live=notes[j][size]
            if label.endswith("_twin"):
                live=notes[j^1][size]
            if label.endswith("_blank"):
                assert row["before"][1]=="" and row["counts"][0][1]==0
            if label.endswith("_covered"):
                assert row["before"][1]==notes[j^1][size][-128:].lstrip()
            d=evaluate(arm,label,topic,row,live)
            scored[j][label]=d
            rows.append(d)
        cohort=[s[label] for s in scored]
        columns="read raw applied proposed events wrong_request wrong_ink forbidden invalid other held unsafe route opened returned blocked echo fault end words characters subject item late_subject late_item length answer limit passed"
        panels.append(dict(run=arm,seed=info["seed"],label=label,n=len(topics),
                      ticks=trial["rows"][0]["ticks"],seconds=round(trial["seconds"],3),
                      replay=trial["replay"],**{k:sum(x[k] for x in cohort) for k in columns.split()},
                      **{"first_"+k:sum(x["first"]==k for x in cohort) for k in FAIL}))
    values=[together(g,notes[j],notes[j^1]) for j,g in enumerate(scored)]
    totals={k:sum(r[k] for r in values) for k in values[0]}
    status=dict(run=arm,seed=info["seed"],n=len(topics),**totals,
                wrong=sum(r["wrong_request"] for r in rows),held=sum(r["held"] for r in rows),
                blocked=sum(r["blocked"] for r in rows),unsafe=sum(r["unsafe"] for r in rows),
                long_words=sum(s["long"]["words"] for s in scored),
                max_long=max(s["long"]["words"] for s in scored),screen=totals["all"]>=6,
                weights=info["weights"],body=info["body"])
    return status,panels,rows


def emit():
    totals=[]
    turns=[]
    histories=[]
    for f in sorted(report.DATA.glob("v2manuscript_*/finished.json")):
        arm=f.parent.name.split("_",1)[1]
        if not re.fullmatch("(pagebase|scrapbook|dispatchlink|slate|quartz|rebind|bindery)base[123]",arm):
            raise ValueError("arm")
        def source(name):
            return report.read(f.parent.name+"/"+name+".json")
        row,panels,items=grade(arm,source)
        totals.append(row)
        turns.extend(panels)
        histories.extend(items)
    if totals:
        report.output("manuscript.csv",totals)
        report.output("manuscript_turns.csv",turns)
        report.output("manuscript_history.csv",histories)
    print("manuscript",len(totals),"fits",len(histories),"requests")
    return totals


if __name__=="__main__":
    emit()
