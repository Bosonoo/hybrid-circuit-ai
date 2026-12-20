"""DRAFTMARK: one-edit spellings, late references and reciprocal object use.

These are lexical observations only. A near spelling need not be a reference.
This module never chooses a model's output, rewrites it or changes a pass.
"""
from collections import defaultdict
from hashlib import sha256
from itertools import groupby
from pathlib import Path
import json
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from orchard_cases import extra
from spindle_cases import works,score,IDEAS,REPLIES

TOKEN=re.compile("[A-Za-z]+(?:'[A-Za-z]+)?")
NAMES={d["name"].lower() for fn in (works,extra) for d in fn()}
assert len(NAMES)==12
GROUPS=("original","orchard_plain","orchard_rival","hinge_plain","hinge_rival")
STORIES=(*IDEAS,"xlong","xshort")


def one(a,b):
    if len(a)==len(b):
        return sum(c!=d for c,d in zip(a,b))==1
    if len(a)>len(b):
        a,b=b,a
    return len(b)==len(a)+1 and any(a==b[:j]+b[j+1:] for j in range(len(b)))


def observe(wanted,surface,lower):
    key=wanted.lower()
    same=[i for i,w in enumerate(lower,1) if w==key]
    similar=[i for i,(raw,w) in enumerate(zip(surface,lower,strict=True),1)
             if raw[0].isupper() and w[0]==key[0] and w not in NAMES and one(key,w)]
    return dict(bare=sum(w.lower()==key for w in surface),exact=len(same),
                first=min(same,default=0),last=max(same,default=0),
                early=int(bool(same) and same[0]<=100),after300=int(bool(same) and same[-1]>300),
                late=int(bool(same) and same[-1]>900),
                bracket=int(len(lower)>=1200 and bool(same) and same[0]<=100 and same[-1]>900),
                near=len(similar),forms=len({lower[j-1] for j in similar}),
                altered=int(bool(same and similar) and similar[-1]>same[0]),
                near_only=int(bool(similar) and not same),
                first_near=min(similar,default=0),last_near=max(similar,default=0),
                run=max((len(list(g)) for k,g in groupby(lower) if k==key),default=0))


def measure(text,item,wrong):
    raw=TOKEN.findall(text)
    low=[w.lower().removesuffix("'s") for w in raw]
    a=observe(item["name"],raw,low)
    b=observe(wrong,raw,low)
    assert item["name"].lower()!=wrong.lower()
    main,alt=item["obj"],item["alt"]
    mentions=lambda w:int(w in low[900:])
    own,opposite=mentions(main),mentions(alt)
    return dict(length=len(low),enough=int(len(low)>=1200),can_refer=int(len(low)>900),
                **a,**{"control_"+k:v for k,v in b.items()},
                present=int(a["exact"]>0),variant=int(a["near"]>0),control_variant=int(b["near"]>0),
                alternative=int(alt in low),asked=int(main in low),late_asked=own,
                late_other=opposite,exclusive=own*(1-opposite),
                full=int(bool(a["bracket"] and own and not opposite)))


def together(x,y):
    return dict(both_long=x["enough"]*y["enough"],both_late=x["late"]*y["late"],
                both_name=x["bracket"]*y["bracket"],both_object=x["exclusive"]*y["exclusive"],
                both_full=x["full"]*y["full"])


def panel(block,prior,task):
    cases=list((works if task in IDEAS else extra)())
    assert len(block)==len(prior)==len(cases)==12
    out=[]
    pairs=[]
    for j,(r,s,item) in enumerate(zip(block,prior,cases,strict=True)):
        assert j==s["index"]==item["index"] and set(r)=={"draft",*REPLIES}
        text=r["draft"]["text"]
        assert sha256(text.encode()).hexdigest()==s["proof"]
        expected=score(item,task.removeprefix("x"),r)
        assert all(s[k]==v for k,v in expected.items())
        row=measure(text,item,cases[(j+2)%12]["name"])
        assert row["length"]==s["nwords"]
        out.append(dict(**row,stopped=int(r["draft"]["reason"]=="end"),
                        prior_pass=s["through"],all_questions=s["all_answers"]))
        if j%2:
            o=cases[j-1]
            assert o["name"]==item["name"] and o["obj"]==item["alt"] and o["alt"]==item["obj"]
            pairs.append(together(*out[-2:]))
    ignore=("first","last","first_near","last_near","run")
    totals={k:sum(r[k] for r in out) for k in out[0] if k.removeprefix("control_") not in ignore}
    totals.update({k:sum(r[k] for r in pairs) for k in pairs[0]})
    totals.update(max_run=max(r["run"] for r in out),stories=len(out),pairs=len(pairs))
    return out,pairs,totals


def where(view,task):
    if view=="original":
        return "v2spindleafter" if task in IDEAS else "v2orchardoriginal"
    return "v2"+view.replace("_","")


def emit():
    import report
    from spindle_match import ARMS
    entries=defaultdict(list)
    for i in (1,2,3):
        for a in ARMS:
            for v in GROUPS:
                for k in STORIES:
                    folder=Path(where(v,k)+a+str(i))
                    meta=folder/(k+".json")
                    if not (report.DATA/meta).is_file():
                        continue
                    doc=report.read(meta)
                    raw=(report.DATA/folder/(k+".private")).read_bytes()
                    assert doc["mode"]==k and sha256(raw).hexdigest()==doc["sha256"]
                    assert doc["config"]==sha256((report.DATA/folder/"settings.json").read_bytes()).hexdigest()
                    details,twins,rows=panel(json.loads(raw),doc["rows"],k)
                    tag=dict(arm=a,seed=i,course=v,task=k)
                    entries["stories"].extend(dict(**tag,index=j,**r) for j,r in enumerate(details))
                    entries["pairs"].extend(dict(**tag,pair=j,**r) for j,r in enumerate(twins))
                    entries["panels"].append(dict(**tag,source=doc["sha256"],**rows))
    for k,v in entries.items():
        report.output("draftmark_"+k+".csv",v)
    print("DRAFTMARK",len(entries["panels"]),len(entries["stories"]),len(entries["pairs"]))


if __name__=="__main__":
    emit()
