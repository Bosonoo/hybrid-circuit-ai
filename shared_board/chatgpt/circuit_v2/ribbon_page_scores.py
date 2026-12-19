"""Verify direct text, compare fixed-alphabet controls and replay physical events."""
from hashlib import sha256
import json
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from keyway_world import atlas
from ribbon_world import Editor
from ribbon_cases import stamp,questions,limit,scene,grade,FAMILIES,SECTIONS


def checked(path):
    return report.read(path) if (report.DATA/path).is_file() else None


def vocabulary():
    from tokenizers import Tokenizer
    path=report.DATA/"v2books/edition1/alphabet.json"
    t=Tokenizer.from_file(str(path))
    book=json.loads(path.read_bytes())["model"]["vocab"]
    allowed=set(chr(c) for c in range(33,127))|{chr(266),chr(288)}
    valid={8+k for word,k in book.items() if word and set(word)<=allowed}
    return t,valid


def recover(doc,f,codec,valid):
    raw=(report.DATA/f.with_suffix(".private")).read_bytes()
    assert sha256(raw).hexdigest()==doc["sha256"]
    i=doc["topic"]
    kind=doc["branch"]
    a=json.loads(raw)
    assert len(a)==len(doc["rows"])==len(questions(i,kind))
    for j,(example,d) in enumerate(zip(a,doc["rows"],strict=True)):
        ids=example["ids"]
        assert all(type(z)==int and 8<=z<4096 for z in ids)
        text=codec.decode([z-8 for z in ids])
        assert text==example["text"]
        n,_=limit(kind,j)
        assert len(ids)==d["n"]<=n and d["turn"]==j
        assert d["bad"]==sum(z not in valid for z in ids)
        assert d["end"] in ("end","limit","control") and (d["end"]=="limit")== (len(ids)==n)
        assert not doc["mask"] or (d["bad"]==0 and text.isascii())
        for k,v in grade(i,kind,j,text,d["end"]).items():
            assert d[k]==v
        if j and kind=="long":
            assert d["restored"]
    return a


def replay(f,rec,bank):
    phase=rec["branch"]
    j=rec["turn"]
    _,cap=limit(phase,j)
    assert rec["cap"]==cap and rec["used"]<=cap+32
    commands=np.load((report.DATA/f).with_suffix(".npy"),allow_pickle=False)
    assert commands.shape==(rec["used"],3) and commands.dtype==np.float32
    assert sha256(commands.tobytes()).hexdigest()==rec["trace"]
    world=Editor(bank,scene(phase,j),questions(0,phase)[j])
    assert sha256(world.frame().tobytes()).hexdigest()==rec["first"]
    tail=over=after=0
    for signal in commands:
        if world.done:
            tail+=1
            after+=int(bool(signal.any()))
        elif world.pending and not world.down and signal[2]>=.65:
            over+=1
        world.step(signal)
    text=(report.DATA/f.with_suffix(".private")).read_bytes()
    assert sha256(text).hexdigest()==rec["text"] and text.decode("ascii")==world.text
    assert not world.done or world.send==world.text or world.early
    assert not rec["restart"] or rec["pause"]>=0
    calc=dict(submitted=int(world.done),release=world.release or 0,after=after,over=over,late=tail,
              presses=world.attempts,dropped=world.dropped,applied=world.applied,early=world.early,
              typed=world.typed,misses=world.missed,ink=len(world.text),held=int(world.down),
              lines=world.row,wrong=world.wrong_field,pending=len(world.pending))
    calc.update(grade(0,phase,j,world.send,"end" if world.done else "lost"))
    for k,v in calc.items():
        assert rec[k]==v,(f,k)
    # The original record used early/late twice. Keep those names for the
    # lexical checks. Independently count the actual submission and tail.
    world.checked_tail=tail
    ok=world.done and tail==32 and not (after or over or world.down or world.pending or
         world.wrong_field or world.early or rec["fault"] or world.missed) and rec["restart"] and rec["withdrawn"]
    assert rec["clean"]==int(ok)
    return world


def combine(rec,sim,verbal,reason):
    exact=bool(sim.done and sim.send==sim.text==verbal and reason=="end")
    clean=bool(exact and rec["clean"])
    cause="ok"
    if rec["fault"]:
        cause="optical_or_motor"
    elif not sim.done:
        cause="clock_limit"
    elif not rec["clean"]:
        cause="unsafe_or_missing_proof"
    elif not exact:
        cause="different_reply"
    elif not rec["answered"]:
        cause="meaning"
    return dict(exact=int(exact),clean_exact=int(clean),both=int(clean and rec["answered"]),failure=cause,
                per_min=3000*len(sim.text)/max(1,rec["used"]-rec["late"]))


def emit():
    if not (report.DATA/"v2books/edition1/alphabet.json").exists():
        return
    codec,valid=vocabulary()
    bank=None
    by_model=[]
    direct=[]
    actual=[]
    tests=[]
    for seed in (1,2,3):
        for arm in FAMILIES:
            tag=arm+str(seed)
            folder=Path("v2ribbondirect"+tag)
            meta=checked(folder/"settings.json")
            if not meta:
                continue
            old,=report.DATA.glob("v2workspace*/"+tag+".json")
            prior=report.read(old.relative_to(report.DATA))
            assert meta["sha256"]==prior["progress"][-1]["sha256"]
            assert meta["available"]==1+len(valid) and meta["packet"]==stamp()
            assert meta["seed"]==seed and meta["model"]==tag
            assert meta["temperature"]==.8 and meta["count"]==prior["plan"]["config"]["count"]
            by_model.append(meta)
            choice={}
            label=dict(model=tag,seed=seed,arm=arm)
            for alias in ("desk","raw"):
                for topic in (0,1):
                    for part in SECTIONS:
                        f=folder/(alias+str(topic)+part+".json")
                        d=checked(f)
                        if not d:
                            continue
                        assert d["config"]==meta and d["mask"]==(alias=="desk")
                        assert d["topic"]==topic and d["branch"]==part
                        data=recover(d,f,codec,valid)
                        for k,(words,row) in enumerate(zip(data,d["rows"],strict=True)):
                            item=dict(**label,alphabet=alias,topic=topic,branch=part,**row,
                                      evidence=d["sha256"],run_seconds=d["seconds"])
                            direct.append(item)
                            choice[alias,topic,part,k]=(item,words["text"])
            home=Path("v2ribbonscreen"+tag)
            if tag=="balladlarge1":
                from ribbon_repeat import SECOND,audit
                if (report.DATA/SECOND/"settings.json").is_file():
                    audit(report.DATA)
                    home=Path(SECOND)
            sensory=checked(home/"settings.json")
            if not sensory:
                continue
            if bank is None:
                bank,stamp_id=atlas(report.DATA)
            def src(label):
                return sha256(Path(__file__).with_name(label+".py").read_bytes()).hexdigest()
            original=sensory["driver"]==src("ribbon_first")
            assert (original and tag=="balladlarge1") or sensory["driver"]==src("ribbon_screen")
            assert sensory["bank"]==stamp_id and sensory["run"]==tag and sensory["packet"]==stamp()
            assert sensory["speech"]==meta["sha256"] and sensory["alphabet"]==meta["alphabet"]
            assert sensory["sight"]==report.read("v2keywaylens/fit.json")["weights"]
            body="gru" if meta["kind"]=="resgru" else "rc"
            assert sensory["motor"]==report.read("v2porthole"+body+str(seed)+"/fit.json")["weights"]
            journeys=[]
            for part in SECTIONS:
                for turn in range(len(questions(0,part))):
                    f=home/(part+str(turn)+".json")
                    rec=checked(f)
                    if not rec:
                        continue
                    assert rec["arm"]==arm and rec["seed"]==seed and rec["branch"]==part and rec["turn"]==turn
                    ref,answer=choice["desk",0,part,turn]
                    sim=replay(f,rec,bank)
                    bound,_=limit(part,turn)
                    # Original observer enforced time only. Award no credit for a
                    # transcript outside, or incompatible with, the direct budget.
                    confined=sim.text==answer[:len(sim.text)]
                    if not original:
                        assert rec["draws"]<=bound
                    metric=combine(rec,sim,answer,ref["end"])
                    if original and not confined:
                        metric.update(clean_exact=0,both=0,failure="unverified_prefix")
                    if rec.get("exhausted"):
                        metric.update(clean_exact=0,both=0,failure="piece_limit")
                    result=dict(model=tag,draws=rec.get("draws",""),exhausted=rec.get("exhausted",""),
                                **{k:v for k,v in rec.items() if k not in ("draws","exhausted")},
                                timed_only=original,prefix=confined,early_submit=sim.early,
                                after_ticks=sim.checked_tail,queued_twice=sim.double,**metric)
                    actual.append(result)
                    journeys.append(result)
            if not original and all((report.DATA/home/(part+".done")).is_file() for part in SECTIONS):
                other=[v for (key,t,_,_),(v,_) in choice.items() if key=="desk" and t==1]
                if len(other)!=6:
                    continue
                total=sum(r["both"] for r in journeys)
                transfer=sum(r["answered"] for r in other)
                tests.append(dict(**label,attempted=len(journeys),missing=6-len(journeys),
                          clean=sum(r["clean_exact"] for r in journeys),joint=total,transfer=transfer,
                          both_stories=sum(r["clean_exact"] for r in journeys if r["branch"] in ("long","short")
                                           and not r["turn"])==2,passed=total==6 and transfer==6))
    for name,rows in (("models",by_model),("text",direct),("actions",actual),("decisions",tests)):
        if rows:
            report.output("ribbon_page_"+name+".csv",rows)
    print("RIBBONPAGE",len(by_model),"models,",len(direct),"direct turns,",len(actual),"physical,",len(tests),"decisions")


if __name__=="__main__":
    emit()
