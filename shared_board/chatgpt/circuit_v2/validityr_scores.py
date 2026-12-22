"""VALIDITYR. Change only the practice pairing content. Recompute the earlier guard too."""
from pathlib import Path
import sys
import csv
import hashlib
import io
import json
import math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import validity_scores as reference
import validityr_cases as lesson
from validity_scores import ROOT,old,c,score,look_scores,reenact

SEAL="b0907e51e4f732b667e9d22be5d30b954a29f223c1656b2b42155a16b649e006"
TOKENS=ROOT/"validityr_synthetic_ids.json"


def encode():
    from tokenizers import Tokenizer
    from report import DATA
    assert lesson.seal()==SEAL
    q=DATA/"v2books/edition1/alphabet.json"
    chars=Tokenizer.from_file(str(q))
    extras=sorted(set(lesson.contents())-set(reference.tape()))
    ids=[[j+8 for j in chars.encode(s).ids] for s in extras]
    obj=dict(deck=SEAL,alphabet=hashlib.sha256(q.read_bytes()).hexdigest(),sequences=ids)
    text=json.dumps(obj,separators=(",",":"))+"\n"
    if not TOKENS.exists():
        with TOKENS.open("x",encoding="utf8",newline="\n") as f:
            f.write(text)
    assert text==TOKENS.read_text(encoding="utf8")


def tape():
    assert lesson.seal()==SEAL
    toks=reference.tape()
    extras=sorted(set(lesson.contents())-set(toks))
    data=json.loads(TOKENS.read_text(encoding="utf8"))
    assert data["alphabet"]==json.loads(reference.TOKENS.read_text(encoding="utf8"))["alphabet"]
    assert data["deck"]==SEAL
    toks.update(dict(zip(extras,data["sequences"],strict=True)))
    assert all(seq and all(8<=k<4096 for k in seq) for seq in toks.values())
    return toks


def assess(cases):
    totals=[]
    for version in ("prior","new"):
        for name in c.KINDS:
            subset=[x for x in cases if x["mode"]==name and x["lesson"]==version]
            for deck in ("unseen","order","fresh","fresh_order","blind","blind_order"):
                base=deck.split("_")[0]
                group=[x for x in subset if x["deck"]==base
                       and (not deck.endswith("_order") or x["equal_words"])]
                assert len(group)==(56 if "_" in deck else 72 if base in ("unseen","order") else 96)
                vals={k:sum(x[k] for x in group) for k in ("pair","accept","protect","equal_ids")}
                ranks=sum(x["yes"]>x["no"]+1e-10 for x in group)
                totals.append(dict(lesson=version,mode=name,deck=deck,n=len(group),
                    **vals,higher=ranks,meets=int(4*vals["pair"]>=3*len(group))))
    def lift(deck):
        return sum(t["pair"]*(1 if t["mode"]=="coupled" else -1)
           for t in totals if t["lesson"]=="new" and t["mode"] in ("coupled","deranged")
           and t["deck"]==deck)
    main=[t for t in totals if t["lesson"]=="new" and t["mode"]=="coupled"]
    passes=int(all(t["meets"] for t in main) and min(lift("fresh"),lift("blind"))>=5)
    return totals,passes,lift("fresh"),lift("blind")


def run():
    tokens=tape()
    course,tests=lesson.decks()
    history=lesson.prev.decks()[0]
    exposure=[]
    cases=[]
    line=[]
    for version,sentences in (("prior",history),("new",course)):
        rows=[(tokens[s],label) for s,label in sentences]
        exposure.append(dict(lesson=version,n=len(rows),tokens=sum(len(z) for z,y in rows),
            examples=old.sha(rows),distinct_tokens=len(set(k for s,y in rows for k in s))))
        models={kind:c.rail.Charge(c.fit(rows,kind)) for kind in c.KINDS}
        cases.extend(dict(lesson=version,**x) for x in look_scores(tokens,models,tests))
        line.extend(dict(lesson=version,**x) for x in reenact(tokens,models))
    totals,passes,x,y=assess(cases)
    assert len(line)==2*4*168
    original={(r["actor"],int(r["seed"]),r["event"],r["mode"]):r for r in
              csv.DictReader((ROOT/"validity_comparison.csv").read_text().splitlines())}
    summary=[]
    grades=[]
    for source,a,i,rows,unused in old.replay():
        if source=="flyleafr":
            continue
        both={}
        for version in ("prior","new"):
            table={(x["panel"],x["event"],x["j"],x["mode"]):x for x in line if x["lesson"]==version}
            for e in (*lesson.prev.EVENTS,"core","all"):
                group=[r for r in rows if e=="all" or (r["event"] in old.CORE if e=="core" else e==r["event"])]
                for mode in reference.CONTACTS:
                    rec=score(group,mode,e,table)
                    if version=="prior":
                        baseline=original[a,i,e,mode]
                        assert all(str(v)==baseline[k] for k,v in rec.items())
                    both[version,e,mode]=rec
                    summary.append(dict(actor=a,seed=i,lesson=version,**rec))
        before=both["prior","all","ordered"]
        last=both["new","all","coupled"]
        first=both["prior","all","ungated"]
        z=both["new","change","coupled"]
        ok=int(z["harm"]==0 and last["stale"]==0 and last["believed"]==0 and
               last["strict"]+1>=first["strict"] and last["utility10"]>=before["utility10"])
        grades.append(dict(actor=a,seed=i,source=old.sha(rows),initial=first["strict"],
               prior=before["strict"],kept=last["strict"],stale=last["stale"],
               imagined=last["believed"],damaged=z["harm"],utility_delta=last["utility10"]-before["utility10"],
               switch=passes,margin_fresh=x,margin_blind=y,memory=ok,gate=ok*passes))
    return dict(exposure=exposure,switch=cases,training=totals,stimuli=line,comparison=summary,grades=grades)


def tables():
    result={}
    for label,rows in run().items():
        stream=io.StringIO()
        csvout=csv.DictWriter(stream,fieldnames=list(rows[0]),lineterminator="\n")
        csvout.writeheader()
        csvout.writerows(rows)
        text=stream.getvalue()
        assert len(text.encode())<960000
        result["validityr_"+label+".csv"]=text
    return result


def emit():
    encode()
    for name,text in tables().items():
        p=ROOT/name
        if not p.exists() or p.read_text(encoding="utf8")!=text:
            p.write_text(text,encoding="utf8",newline="\n")


def check():
    for name,text in tables().items():
        assert text==(ROOT/name).read_text(encoding="utf8")
    print("VALIDITYR public replay verified")


if __name__=="__main__":
    if sys.argv[1:]==["--build"]:
        emit()
    check()
