"""RECTO. Trace an inspected word from ink to speech and reinstate one trained veto."""
from pathlib import Path
import re
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from scriptorium_cases import prompts,carry
from inset_cell import DIGITS,ROWS,sheets,ascii_light
from foreleaf_cases import signature,PRIMARY,TEST,seal
from foldback_cases import excerpt

SPLIT=("return","single")
ROLES=("name","object","job","line")
ROUTES=("direct","own","chosen","veto","shift")
SOURCE=("own","request")
COST=1  # tenths
EXAM=("body","viewport","calibrated","slots","stopped","strongest","spelling","name_top",
      "reader_on","inspected","alone","delivered","unaided","wrong_name")


def lock():
    assert set(ROLES)==set(TEST) and ROWS==32 and DIGITS==10
    return signature([SPLIT,ROLES,ROUTES,SOURCE,EXAM,COST,ROWS,DIGITS,seal(),[4,2,1,1]])


def goal(what,t,name):
    if what=="object":
        return t["item"]
    if what=="job":
        return t["job"]
    return name or ""


def texts(v,books,tasks):
    own=[b.get("opening",{}).get("text","")+"\n"+b["story"]["text"]
         if "opening" in b else b["story"]["text"] for b in books]
    request=[t["request"] for t in tasks] if carry(v) else prompts(v)
    return dict(own=own,request=request)


def tokens(text):
    return re.findall("[A-Za-z]+",text)


def examine(signals,full,visible,j,word,who,pins,eye,answer):
    raw=excerpt(full,"own",j)
    ink=tokens(raw)
    seen=tokens(bytes((visible+32).astype("uint8")).decode("ascii"))
    here=seen[:ROWS]
    # Compare exact case for utterance. Case folding is a separate diagnosis.
    ids=[z for z,w in enumerate(here) if w==word]
    shares=signals.evidence[j]
    assert len(shares)==ROWS and torch.isfinite(shares).all()
    best=int(shares.argmax())
    unique=bool((shares==shares[best]).sum()==1 and shares[best]>0.)
    first=here[best] if unique and best<len(here) else ""
    order=sum(float(shares[k])>max((float(shares[z]) for z in ids),default=1.)
              for k in range(len(here)))+1 if ids else 0
    spelling=False
    fit=False
    if ids:
        z=ids[0]
        pieces=pins.lexeme(ascii_light(word))+[3]
        assert eye.pieces[j,z].tolist()==(pieces+[0]*DIGITS)[:DIGITS]
        fit=len(pieces)<=DIGITS
        if fit:
            out=answer[j,:len(pieces)]
            scores,indices=out.topk(2,1)
            spelling=bool((scores[:,0]>scores[:,1]).all() and indices[:,0].tolist()==pieces)
    return dict(body=int(word in tokens(full)),viewport=int(word in ink),
            folded=int(bool(word and word.lower() in [s.lower() for s in ink])),
            calibrated=int(word in seen),slots=int(bool(ids)),stopped=int(fit),
            strongest=int(bool(word and first==word)),spelling=int(spelling),
            name_top=int(bool(who and first==who)),first=int(bool(first and best==0)),
            weight=float(shares[ids].sum()) if ids else 0.,peak=float(shares[best]),rank=order,
            location=best if unique else -1,occupancy=len(here),reader_on=int(signals.enable[j]>0.),
            enable=float(signals.enable[j]),total=float(shares.sum()))


def cue(writer,prompt,n):
    return sheets([writer.pins.encode(ascii_light(prompt)) for _ in range(n)]).x


def swap(what):
    return ROLES[(ROLES.index(what)+1)%len(ROLES)]


def route(current,admitted,other):
    return dict(direct=False,own=True,chosen=bool(current),
          veto=bool(current and admitted),shift=bool(current and other))


def score(trial,decisions):
    x={}
    for m,on in decisions.items():
        raw=trial["values"]["own" if on else "direct"]
        paid=on if m in ("own","direct") else decisions["chosen"]
        x[m]=dict(correct=raw["correct"],harm=raw["harm"],repair=raw["repair"],
          strict=raw["strict"],lost=int(trial["values"]["chosen"]["strict"] and not raw["strict"]),
          new_strict=raw["new_strict"],paid=int(paid),read=int(on),
          utility10=10*raw["correct"]-COST*int(paid))
    return x


def totals(rows):
    assert len(rows)==192 and {r["panel"] for r in rows}==set(SPLIT)
    arr=[]
    for what in (*ROLES,"all"):
        group=[r for r in rows if what in ("all",r["what"])]
        for arm in ROUTES:
            vals=[r["arms"][arm] for r in group]
            arr.append(dict(what=what,arm=arm,n=len(group),
                            **{k:sum(v[k] for v in vals) for k in vals[0]}))
    return arr


def decision(scores,same):
    by={(r["what"],r["arm"]):r for r in scores}
    gate=by["all","veto"]
    delta=gate["correct"]-by["all","chosen"]["correct"]
    shift=gate["correct"]-by["all","shift"]["correct"]
    item,job=[by[k,"veto"]["correct"]-by[k,"direct"]["correct"] for k in ("object","job")]
    cost=sum(by[k,"veto"]["harm"] for k in ("object","job"))
    lost=gate["lost"]
    ok=delta>=4 and shift>=2 and min(item,job)>=0 and cost<=1 and lost<=1 and same==192
    return dict(passed=int(ok),benefit=delta,comparison=shift,items=item,jobs=job,
          harmful=cost,lost=lost,verified=same)
