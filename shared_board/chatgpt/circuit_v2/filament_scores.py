"""Numeric evidence for FILAMENT only. Private answer text and waveforms stay private."""
from pathlib import Path
from collections import defaultdict
from statistics import mean,median
import sys
import math
import json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from filament_run import (TRIALS,KEYS,TIMES,DECKS,ARMS,settings,arm_banks,conditions,
           signature,digest,EPS,TOL,CAP,inputs,simple)

ROOT=report.DATA
COUNT=("stop","contacts","correct","other","literal","limit","clipped")


def archive(f,expected):
    assert digest(ROOT/f)==expected
    return json.loads((ROOT/f).read_bytes())


def state_row(meta,activity):
    n=len(activity)
    assert n==24 and set(d["form"] for d in activity)=={0,1}
    for a in activity:
        assert 0<a["pieces"] and 0.<=a["survival"]<=1.+1.e-7
        assert all(-1.e-7<=a[k]<=1.+1.e-7 for k in ("piece_cancel","row_cancel","abs_alignment","cue"))
        assert -1.00001<=a["signed_cos"]<=1.00001 and a["surviving"]<=a["deposit"]+1.e-7
        assert abs(a["net_change"]-a["echo"]+a["other"])<1.e-6
    fields=sorted(set(activity[0])-{"form","sample"})
    return dict(**meta,n=n,**{"p50_"+k:median(a[k] for a in activity) for k in fields})


def summary(src):
    assert len(src)==24
    return dict(n=len(src),**{k:sum(s[k] for s in src) for k in COUNT},
                mean_logp=mean(s["logp"] for s in src),mean_margin=mean(s["margin"] for s in src),
                p50_p=median(math.exp(s["logp"]) for s in src),positive=sum(s["margin"]>0 for s in src),
                max_error=max(s["difference"] for s in src))


def effects(stats,phys):
    keep,remove,exchange,nearby,restore=(stats[key] for key in ARMS)
    loss=keep["mean_margin"]-exchange["mean_margin"]
    gain=restore["correct"]-keep["correct"]
    return dict(baseline=keep["correct"],removed=remove["correct"],nearby=nearby["correct"],
               exchanged=exchange["correct"],restored=restore["correct"],delta=gain,
               opposite_base=keep["other"],opposite_exchange=exchange["other"],
               opposite_nearby=nearby["other"],opposite_restore=restore["other"],
               signed_loss=loss,changed_pair=int(loss>=1.),
               more_opposites=int(exchange["other"]>nearby["other"]),
               extra_three=int(gain>=3 and restore["other"]<=keep["other"]),
               selected_minus_other=nearby["correct"]-remove["correct"],
               **{q+"_survival":phys[q]["p50_survival"] for q in phys})


def collect(t,stamp,a,i,deck,k,receipt,old,bag,f):
    n=arm_banks(a)
    expected=inputs(bag,deck,k)
    records=archive(f.with_suffix(".private"),receipt["proof"])
    assert records.keys()==receipt["rows"].keys()
    assert set(records)=={deck+"_"+k+str(j)+"_"+time for time in TIMES for j in (0,1)}
    errors=receipt["errors"]
    assert all(0<=x<=EPS for x in errors.values())
    assert set(errors)==({"matrix_error","echo_error","closed_bank","closed_echo"} if n else set())
    if n:
        assert digest(ROOT/f.with_suffix(".npz"))==receipt["arrays"]
    else:
        assert not receipt["arrays"]
    t["receipts"].append(dict(**stamp,seconds=receipt["seconds"],proof=receipt["proof"],
                arrays=receipt["arrays"],record=digest(ROOT/f),
                **{k:errors.get(k,"") for k in ("matrix_error","echo_error","closed_bank","closed_echo")}))
    for time in TIMES:
        meta=dict(**stamp,when=time)
        act=defaultdict(list)
        score=defaultdict(list)
        for j in range(2):
            place=deck+"_"+k+str(j)+"_"+time
            v=receipt["rows"][place]
            assert set(v["effects"])==set(records[place])==set(conditions(n))
            assert set(v["activity"])==({"original","available","asked","decision"} if n else set())
            for phase,arr in v["activity"].items():
                assert len(arr)==12
                for m,d in enumerate(arr):
                    raw=dict(form=j,sample=m,**d)
                    act[phase].append(raw)
                    t["terms"].append(dict(**meta,phase=phase,**{**raw,"pre_question_echo":d.get("pre_question_echo","")}))
            for variant,vals in v["effects"].items():
                assert len(vals)==12
                for m,s in enumerate(vals):
                    g=records[place][variant][m]
                    number=expected[m]["expected"]
                    end=int(g["reason"]=="end")
                    assert 1<=s["width"]<CAP and s["stop"]==end and s["limit"]==1-end
                    assert s["correct"]==int(end and simple(g["text"])==simple(number))
                    assert s["literal"]==int(end and g["text"]==number)
                    assert s["other"]==int(end and simple(g["text"])==simple(expected[m^1]["expected"]))
                    assert s["correct"]+s["other"]<=1
                    assert math.isfinite(s["margin"]) and abs(s["margin"]-s["logp"]+s["foil"])<1.e-7
                    assert max(s["logp"],s["foil"])<=1.e-9 and s["difference"]<=TOL
                    if variant=="keep":
                        assert g==old[place][m]["greedy"] and not s["clipped"]
                        assert max(abs(b-c) for b,c in zip([s["logp"],s["foil"]],
                                   old[place][m]["likelihood"],strict=True))<=TOL
                    elif time=="now" and variant=="restore":
                        assert g==records[place]["keep"][m] and not s["clipped"]
                    score[variant].append(s)
                    t["items"].append(dict(**meta,variant=variant,form=j,sample=m,**s))
        # Provide one fixed header even when no question-only probe is involved.
        phys={}
        for phase,arr in act.items():
            phys[phase]=state_row(dict(**meta,phase=phase),arr)
            row=phys[phase]
            row.setdefault("p50_pre_question_echo","")
            t["strength"].append(row)
        stats={v:summary(z) for v,z in score.items()}
        for v,sm in stats.items():
            base=score["keep"]
            changed=score[v]
            rescued=sum(1 for x,y in zip(base,changed) if not x["correct"] and y["correct"])
            spoiled=sum(1 for x,y in zip(base,changed) if x["correct"] and not y["correct"])
            assert sm["correct"]==stats["keep"]["correct"]+rescued-spoiled
            t["answers"].append(dict(**meta,variant=v,**sm,rescued=rescued,spoiled=spoiled))
        if n:
            change=effects(stats,phys)
            t["changes"].append(dict(**meta,**change))


def emit():
    t=defaultdict(list)
    src=report.read("v2rollcallpool/sources.json")
    assert signature(src["pool"])==src["items"]
    for a in TRIALS:
        for i in (1,2,3):
            p=Path("v2filament"+a+str(i))
            if not (ROOT/p/"settings.json").exists():
                continue
            tag=dict(arm=a,seed=i)
            cfg=report.read(p/"settings.json")
            prev=Path("v2rollcallafter"+a+str(i))
            ref=report.read(prev/"result.json")
            assert cfg==settings(ref,a,i) and cfg["pool"]==signature(src)
            old=archive(prev/"rows.private",cfg["earlier"])
            complete=(ROOT/p/"result.json").is_file()
            parts={}
            for deck in DECKS:
                for k in KEYS:
                    stem=deck+"_"+k
                    file=p/(stem+".json")
                    if not (ROOT/file).is_file():
                        continue
                    doc=report.read(file)
                    assert doc["settings"]==signature(cfg)
                    parts[stem]=digest(ROOT/file)
                    collect(t,dict(**tag,deck=deck,field=k),a,i,deck,k,doc,old,src["pool"],file)
            t["fits"].append(dict(**tag,done=int(complete),groups=len(parts),earlier=ref["private"],
                   frozen=cfg["proof"]["sha256"],parameters=cfg["proof"]["count"],banks=cfg["banks"],
                   tolerance=TOL,error=EPS,setup=signature(cfg),**cfg["files"]))
            if complete:
                assert len(parts)==6 and report.read(p/"result.json")==dict(settings=signature(cfg),groups=parts)
                if arm_banks(a):
                    q={(v["deck"],v["field"]):v for v in t["changes"] if v["arm"]==a and
                       v["seed"]==i and v["when"]=="user"}
                    v=q["original","name"]
                    t["predictions"].append(dict(**tag,primary=int(a=="onceballadlarge"),
                          below_half=int(v["available_survival"]<.5),
                          margin_drop=v["changed_pair"],more_opposites=v["more_opposites"],
                          extra_three=v["extra_three"],below_three_job=int(q["fresh","job"]["delta"]<3),
                          below_three_object=int(q["fresh","object"]["delta"]<3)))
    print("FILAMENT",len(t["receipts"]),len(t["predictions"]))
    for key,rows in t.items():
        width=1000 if key=="terms" else 2000
        for i in range(0,len(rows),width):
            suffix=("_%02d"%(1+i//width)) if key in ("items","terms") else ""
            assert suffix or not i
            report.output("filament_"+key+suffix+".csv",rows[i:i+width])


if __name__=="__main__":
    emit()
