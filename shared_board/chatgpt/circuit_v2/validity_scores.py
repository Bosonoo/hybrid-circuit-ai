"""VALIDITY. Fully public counterfactual replay with controls from the same starting worlds."""
from pathlib import Path
from collections import Counter
import sys
import csv
import json
import hashlib
import io
import math
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import validity_cases as t
import validity_cell as c
import misgiving_scores as old

ROOT=old.ROOT
CONTACTS=("ungated","always","never","label",*c.KINDS)
SEAL="05a8443778e55202caed96f03db69cca6101f11bfe2c09021d209b9ed3f51eeb"
TOKENS=ROOT/"validity_synthetic_ids.json"


def encode():
    # Only the synthetic course strings and prompts, no authored material.
    from tokenizers import Tokenizer
    from report import DATA
    assert SEAL==t.seal()
    q=DATA/"v2books/edition1/alphabet.json"
    tokenizer=Tokenizer.from_file(str(q))
    ids=[[j+8 for j in tokenizer.encode(s).ids] for s in t.contents()]
    facts=dict(deck=SEAL,alphabet=hashlib.sha256(q.read_bytes()).hexdigest(),sequences=ids)
    text=json.dumps(facts,separators=(",",":"))+"\n"
    if TOKENS.exists():
        assert text==TOKENS.read_text(encoding="utf8")
    else:
        with TOKENS.open("x",encoding="utf8",newline="\n") as file:
            file.write(text)


def tape():
    data=json.loads(TOKENS.read_text(encoding="utf8"))
    assert SEAL==t.seal()==data["deck"]
    assert all(ids and all(8<=k<4096 for k in ids) for ids in data["sequences"])
    return dict(zip(t.contents(),data["sequences"],strict=True))


def look_scores(toks,models,panels):
    for kind,model in models.items():
        for name,pairs in panels.items():
            for j,(a,b) in enumerate(pairs):
                pa,pb=toks[a],toks[b]
                same=int(Counter(a.split())==Counter(b.split()))
                exact=int(Counter(pa)==Counter(pb))
                y,n=model.drive(pa),model.drive(pb)
                if exact and kind=="counts":
                    assert abs(y-n)<1.e-10
                assert not (abs(y)<1.e-12 or abs(n)<1.e-12)
                yield dict(mode=kind,deck=name,j=j,frame=j//(8 if name=="fresh" else 6),
                   name_index=j%(8 if name=="fresh" else 6),equal_words=same,equal_ids=exact,
                   yes=y,no=n,accept=int(y>0.),protect=int(n<=0.),pair=int(y>0. and n<=0.))


def evaluate(items):
    totals=[]
    for mode in c.KINDS:
        for deck in ("unseen","order","fresh","fresh_order"):
            group=[s for s in items if s["mode"]==mode and (s["deck"]==deck or
                 (deck=="fresh_order" and s["deck"]=="fresh" and s["equal_words"]))]
            assert len(group)==dict(unseen=72,order=72,fresh=96,fresh_order=56)[deck]
            val={k:sum(s[k] for s in group) for k in ("equal_ids","accept","protect","pair")}
            totals.append(dict(mode=mode,deck=deck,n=len(group),**val,
                               meets=int(4*val["pair"]>=3*len(group))))
    def fresh(mode):
        return next(r["pair"] for r in totals if (r["mode"],r["deck"])==(mode,"fresh"))
    lift=fresh("coupled")-fresh("deranged")
    clear=int(all(r["meets"] for r in totals if r["mode"]=="coupled") and 20*lift>=96)
    return totals,clear,lift


def reenact(toks,models):
    for p,strings in t.turns():
        for kind,m in models.items():
            seen=[m.drive(toks[s]) for s in strings]
            assert len(seen) in (2,3)
            hold=c.rail.initial(1)
            for count,s in enumerate(strings):
                hold=m.listen(hold,[toks[s]])
                assert hold[0]==max(seen[:count+1])
                assert m.listen(hold,[[]])[0]==hold[0]
            yield dict(panel=p[0],event=p[1],j=p[2],mode=kind,opening=seen[0],
               middle=seen[1] if len(seen)==3 else -1.,question=seen[-1],hold=max(seen),
               veto=int(max(seen)>0.))


def score(rows,mode,scope,lookup):
    n=len(rows)
    d=dict.fromkeys(old.GRADE,0)
    flips=foregone=0
    for r in rows:
        event=r["event"]
        if mode in c.KINDS:
            held=lookup[r["panel"],event,r["j"],mode]["veto"]
        else:
            held=int(mode=="label" and event=="change")
        request=r["live_look"]
        call=int(request and not held) if mode not in ("always","never") else int(mode=="always")
        flips+=int(request!=call)
        before=r["live_correct"]
        key="always_" if call else "never_"
        foregone+=int(before>r[key+"correct"])
        for k in d:
            d[k]+=r[key+k]
    assert d["correct"]==d["direct"]+d["gain"]-d["harm"]
    assert d["utility10"]==10*d["correct"]-d["look"]
    return dict(mode=mode,event=scope,n=n,**d,changed=flips,earlier_lost=foregone)


def run():
    toks=tape()
    lesson,panels=t.decks()
    lines=[(toks[v],y) for v,y in lesson]
    models={m:c.rail.Charge(c.fit(lines,m)) for m in c.KINDS}
    cases=list(look_scores(toks,models,panels))
    totals,meets,net=evaluate(cases)
    records=list(reenact(toks,models))
    index={(x["panel"],x["event"],x["j"],x["mode"]):x for x in records}
    assert len(index)==672
    summary=[]
    outcomes=[]
    visited={}
    for source,a,i,rows,counts in old.replay():
        if source=="flyleafr":
            checks=visited[a,i]
            for r in rows:
                now=index[r["panel"],r["event"],r["j"],"ordered"]
                assert now["veto"]==r["hold"]
                assert r["live_look"]==int(r["level"]>0. and not r["hold"])
            for k in old.GRADE:
                assert sum(r["live_"+k] for r in rows)==checks[k]
            next(x for x in outcomes if (x["actor"],x["seed"])==(a,i))["guard_verified"]=1
            continue
        tab={}
        for e in (*t.EVENTS,"core","all"):
            group=[r for r in rows if e=="all" or (r["event"] in old.CORE if e=="core" else e==r["event"])]
            for mode in CONTACTS:
                x=tab[e,mode]=score(group,mode,e,index)
                summary.append(dict(actor=a,seed=i,**x))
        first=tab["all","ungated"]
        last=tab["all","coupled"]
        before=visited[a,i]=tab["all","ordered"]
        z=tab["change","coupled"]
        ok=int(z["harm"]==0 and last["stale"]==0 and last["believed"]==0 and
               last["strict"]+1>=first["strict"] and last["utility10"]>=before["utility10"])
        outcomes.append(dict(actor=a,seed=i,source=old.sha(rows),guard_verified=0,
          former_strict=first["strict"],kept=last["strict"],damaged=z["harm"],stale=last["stale"],
          imagined=last["believed"],utility_delta=last["utility10"]-before["utility10"],
          wiring=meets,margin_pairs=net,memory=ok,gate=meets*ok))
    assert outcomes
    return dict(switch=cases,training=totals,stimuli=records,comparison=summary,grades=outcomes)


def files():
    f={}
    for name,items in run().items():
        stream=io.StringIO()
        out=csv.DictWriter(stream,fieldnames=list(items[0]),lineterminator="\n")
        out.writeheader()
        out.writerows(items)
        body=stream.getvalue()
        assert len(body.encode())<950000
        f["validity_"+name+".csv"]=body
    return f


def emit():
    encode()
    for name,text in files().items():
        p=ROOT/name
        if not p.exists() or p.read_text(encoding="utf8")!=text:
            p.write_text(text,encoding="utf8",newline="\n")


def check():
    for name,text in files().items():
        assert (ROOT/name).read_text(encoding="utf8")==text,name
    print("VALIDITY public replay verified")


if __name__=="__main__":
    if sys.argv[1:]==["--build"]:
        emit()
    check()
