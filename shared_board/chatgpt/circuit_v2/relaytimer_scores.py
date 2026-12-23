"""RELAYTIMER. Recount from completed runs, with no generated text in Git."""
from collections import defaultdict
from pathlib import Path
from hashlib import sha256
import sys
import math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import relaytimer_cases as c
import relaytimer_totals as calc
import report

ROOT=report.DATA.resolve()


def load(p):
    record=report.read(p)
    return record,report.FILES[p.as_posix()]


def digest(p):return sha256(p.read_bytes()).hexdigest()


def study(t,i):
    p=Path(f"v2relaytimer{i}")
    if not (ROOT/p/"settings.json").is_file():return
    cfg,seal=load(p/"settings.json")
    words,train,deck=c.data(ROOT,i)
    _,lex,letters=c.parent.b.previous.contacts(ROOT,i)
    assert cfg["seed"]==i and cfg["practice"]==c.SIGN(train)
    assert cfg["test"]==c.SIGN(deck)and cfg["alphabet"]==c.SIGN(words)and words==lex
    assert cfg["letters"]==sha256(letters.tobytes()).hexdigest()
    assert cfg["order"]==c.SIGN(list(c.orders(i)))
    assert all(digest(Path(__file__).with_name(k+".py"))==v for k,v in cfg["method"].items())
    parent=Path(f"v2knotwork{i}")
    previous={a:load(parent/(a+".json"))for a in ("recent","gru")}
    assert cfg["earlier"]=={k:v[1] for k,v in previous.items()}
    assert cfg["control"]==load(Path(f"v2relaytime{i}")/"restore.json")[1]
    t["seeds"].append(dict(**{k:v for k,v in cfg.items()if k not in ("method","earlier")},
                       method=c.SIGN(cfg["method"]),settings=seal,**cfg["earlier"]))
    codes={tuple(z):j for j,z in enumerate(letters)}
    for j,(panel,group,world,route,kind,prompt,answer)in enumerate(deck):
        t["items"].append(dict(seed=i,j=j,panel=panel,group=group,world=world,route=route,kind=kind,
                  problem=c.SIGN(prompt)[:24],gold=words.index(answer)))
    for a in calc.ARMS:
        name="timed"if a=="pooled"else a
        file=p/(name+".json")
        if not (ROOT/file).exists():continue
        rec,fit=load(file)
        assert rec["settings"]==seal and rec["model"]==digest(ROOT/p/(name+".npz"))
        assert rec["initial"]==previous["gru"if name=="gru"else"recent"][0]["learned"]
        assert rec["arm"]==name and rec["seed"]==i
        assert len(rec["steps"])==(0 if name=="before"else c.STEPS)
        assert (rec["before"]==rec["final"])==(name=="before")
        if a!="pooled":
            t["fits"].append(dict(**{k:v for k,v in rec.items()if k!="steps"},steps=len(rec["steps"]),receipt=fit))
            for k,(idx,step)in enumerate(zip(c.orders(i),rec["steps"]),1):
                assert step["step"]==k and step["korder"]==c.SIGN(idx)[:20]
                assert math.isfinite(step["norm"]+step["loss"]+step["stop"])
                t["updates"].append(dict(arm=name,seed=i,**step))
        ef=p/(a+"_exam.json")
        rf=p/(a+"_replay.json")
        if not (ROOT/ef).exists():continue
        raw,exam=load(ef)
        proof=raw["proof"]
        assert proof["settings"]==seal and proof["weights"]==fit
        assert proof["arm"]==a and proof["seed"]==i and len(proof["rows"])==len(deck)
        receipt=dict(seed=i,arm=a,fit=fit,exam=exam,seconds=raw["seconds"],
                     causal=raw["causal"],tolerance=raw["largest"],signature=c.SIGN(proof))
        if not (ROOT/rf).exists():
            t["exam"].append(dict(**receipt,replay="",again=-1,verified=0))
            continue
        replay,restore=load(rf)
        assert replay["signature"]==receipt["signature"]and replay["exam"]==exam
        assert max(raw["largest"],replay["largest"])<1.e-4
        t["exam"].append(dict(**receipt,replay=restore,again=replay["seconds"],verified=1))
        for j,z in enumerate(proof["rows"]):
            outputs=[-2 if tie else codes.get(tuple(ids),-1)for tie,ids in zip(z["ties"],z["issued"],strict=True)]
            assert len(outputs)==(8 if a=="timed"else 1)
            target=words.index(deck[j][-1])
            d=z["d"]
            chosen=outputs[d-1]if a=="timed"else outputs[0]
            bits=sum((v==target)<<k for k,v in enumerate(outputs))if a=="timed"else -1
            t["calls"].append(dict(seed=i,j=j,arm=a,d=d,mask=bits,issued=chosen,ok=int(chosen==target),
                              emission=c.SIGN(z["issued"])[:16]))
    calc.score(t,i)


def emit():
    t=defaultdict(list)
    for i in (1,2,3):study(t,i)
    for k,v in t.items():
        for j in range(0,len(v),2000):
            report.output("relaytimer_%s_%03d.csv"%(k,j//2000+1),v[j:j+2000])
    print("RELAYTIMER",len(t["exam"]),"exams",t["decision"])


if __name__=="__main__":emit()
