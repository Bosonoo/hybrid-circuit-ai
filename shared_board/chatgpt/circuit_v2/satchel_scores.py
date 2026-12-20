"""Verified diagnostic by model, question, attribute, pair and seed. No answers published."""
from collections import defaultdict
from hashlib import sha256
import json
import math
from pathlib import Path
from statistics import mean
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from ribbon_port import SheetAlphabet
from refrain_cases import simple
from satchel_cases import KEYS,QUESTIONS,FILLER,CAP,EPS,ARMSET,COMMON,PARTS,plan,stamp
from satchel_run import code,digest,arm_banks


def verify(sub,phase,arm,seed,codec,mask):
    prefix=dict(arm=arm,phase=phase,seed=seed)
    folder=report.DATA/sub
    info=report.read(sub/"result.json")
    cfg=info["settings"]
    assert all(cfg[k]==v for k,v in prefix.items())
    assert cfg["study"]==stamp() and cfg["code"]==code()
    repeat=cfg.get("reset_repeat","")
    if repeat:
        if arm=="fourballadlarge":
            assert phase=="prior"
        else:
            assert cfg["launcher"]==digest(Path(__file__).with_name("satchel_tolerance.py"))
        assert repeat==digest(Path(__file__).with_name("satchel_recheck.py"))
    assert info["banks"]==arm_banks(arm)
    src=Path(("v2refrainfit" if phase=="prior" else "v2spindlefit")+arm+str(seed))
    final=report.read(src/"progress.jsonl",True)[-1]
    assert final["kind"]=="finished" and final["sha256"]==cfg["proof"]["sha256"]
    assert cfg["proof"]["alphabet"]==digest(report.DATA/"v2books/edition1/alphabet.json")
    raw=(folder/"rows.private").read_bytes()
    assert sha256(raw).hexdigest()==info["private"]
    doc=json.loads(raw)
    cases=COMMON+(PARTS if info["banks"]==2 else ())
    assert len(doc)==info["conditions"]==len(cases)*6
    def width(s):
        return len(codec.encode(s).ids)
    assert width(FILLER)==68
    rows=[]
    for j,k in enumerate(KEYS):
        items=plan(k)
        for form,q in enumerate(QUESTIONS[j]):
            name=k+str(form)+"_"
            if not info["banks"]:
                assert doc[name+"user"]==doc[name+"swap"]==doc[name+"restore"]
            for cond in cases:
                samples=doc[name+cond]
                for i,(case,sample) in enumerate(zip(items,samples,strict=True)):
                    guess=sample["greedy"]
                    ids=guess["ids"]
                    assert len(ids)<=CAP and all(8<=n<len(mask) and mask[n] for n in ids)
                    assert guess["text"]==codec.decode([x-8 for x in ids])
                    assert guess["reason"]==("limit" if len(ids)==CAP else "end")
                    assert 0<=guess["blocked"]<=min(CAP,len(ids)+1)
                    assert (sample["question"],sample["passage"],sample["told"])==(width(q),68,width(case["text"]))
                    left=""
                    if info["banks"]==2:
                        use=items[i^int(cond=="swap")]
                        left=0 if cond in ("reset","user","links") else min(width(use["text"]),max(0,32-width(q)))
                    assert sample["kept"]==left
                    yes,no=sample["likelihood"]
                    assert math.isfinite(yes) and math.isfinite(no) and max(yes,no)<=0
                    assert sample["gap"]==samples[i^1]["gap"]>=0
                    ended=guess["reason"]=="end"
                    got=simple(guess["text"])
                    record=dict(**prefix,attribute=k,wording=form,condition=cond,side=i%2,pair=i//2,
                        exact=int(ended and got==simple(case["expected"])),
                        foil=int(ended and got==simple(items[i^1]["expected"])),stopped=int(ended),
                        correct_score=yes,other_score=no,gap=sample["gap"],margin=yes-no,
                        kept=left,words=sample["told"],question=sample["question"],
                        output=sha256(guess["text"].encode()).hexdigest(),blocked=guess["blocked"],length=len(ids))
                    if cond=="reset":
                        assert (sample["gap"]<EPS if repeat else sample["gap"]==0)
                        assert samples[0]["greedy"]==guess
                    rows.append(record)
    return rows,dict(**prefix,banks=info["banks"],seconds=info["seconds"],count=len(rows),
                     receipt=info["private"],test=stamp(),weights=final["sha256"],**cfg["code"],
                     launcher=cfg.get("launcher",""),reset_repeat=repeat,reset_max=max(r["gap"] for r in rows if r["condition"]=="reset"))


def summarize(rows):
    assert len(rows)%2==0
    joint=list(zip(rows[::2],rows[1::2],strict=True))
    keys=("condition","wording","attribute","pair")
    assert all(all(a[k]==b[k] for k in keys) and a["side"]==0 and b["side"]==1 for a,b in joint)
    margin=[(a["margin"]+b["margin"])*.5 for a,b in joint]
    if rows[0]["condition"]=="reset":
        assert max(map(abs,margin))<EPS
    result={k:sum(v[k] for v in rows) for k in ("exact","foil","stopped","blocked")}
    result.update(n=len(rows),both=sum(a["exact"]*b["exact"] for a,b in joint),
                  same=sum(a["output"]==b["output"] for a,b in joint),
                  positive=sum(x>EPS for x in margin),negative=sum(x<-EPS for x in margin),
                  mean=mean(margin),separate=sum(a["gap"]>EPS for a,b in joint),
                  surviving=sum(r["kept"] for r in rows) if rows[0]["kept"]!="" else "")
    return result,margin


def verdict(panels):
    assert all(len(panels[k][1])==36 for k in COMMON)
    def hits(key):
        return panels[key][0]["exact"]
    x=hits("assistant")-hits("user")
    y=hits("restore")-hits("user")
    z=hits("restore")-hits("swap")
    margins=[left-right for left,right in zip(panels["restore"][1],panels["swap"][1],strict=True)]
    boost=mean(margins)
    improved=sum(t>EPS for t in margins)
    return dict(**{k:hits(k) for k in COMMON},speaker_gain=x,rescue=y,over_swap=z,
                paired_gain=boost,pairs_improved=improved,behaviour=x>=8 and min(y,z)>=6,
                signal=boost>=.5 and improved>=24)


def emit():
    from tokenizers import Tokenizer
    vocab=report.DATA/"v2books/edition1/alphabet.json"
    if not vocab.exists():
        return
    codec=Tokenizer.from_file(str(vocab))
    port=SheetAlphabet(vocab)
    tables=defaultdict(list)
    for phase in ("prior","after"):
        for seed in (1,2,3):
            for arm in ARMSET if phase=="prior" else ARMSET[:-1]:
                sub=Path("v2satchel"+phase+arm+str(seed))
                if not (report.DATA/sub/"result.json").exists():
                    continue
                rows,proof=verify(sub,phase,arm,seed,codec,port.mask)
                tables["settings"].append(proof)
                tables[phase+"_"+str(seed)].extend(rows)
                results={}
                meta=dict(phase=phase,arm=arm,seed=seed)
                for mode in COMMON+(PARTS if proof["banks"]==2 else ()):
                    selected=[r for r in rows if r["condition"]==mode]
                    results[mode]=summarize(selected)
                    tables["panels"].append(dict(**meta,condition=mode,**results[mode][0]))
                    for kind in KEYS:
                        for form in (0,1):
                            panel=[r for r in selected if r["attribute"]==kind and r["wording"]==form]
                            details,_=summarize(panel)
                            tables["questions"].append(dict(**meta,condition=mode,attribute=kind,
                                                           wording=form,**details))
                tables["decisions"].append(dict(**meta,**verdict(results)))
    for name,records in tables.items():
        report.output("satchel_"+name+".csv",records)


if __name__=="__main__":
    emit()
