"""BRAID. Only scores, timings, digests and outcome comparisons leave the lab."""
from collections import defaultdict
from pathlib import Path
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import braid_totals as score
from writelink_scores import grade,run
import foreshadow_grade as g
from rattan_scores import read,digest,ROOT,HERE,Tokenizer
from seafold_wire import stamp
from foreshadow_read import freeze
import numpy as np
import torch


def fits(t,i,home):
    check=home/"linked/check.json"
    if not check.is_file():return []
    audit=read(check)["proof"]
    config=audit["plan"]
    spec=config["parent"]
    gate=ROOT/f"v2secondpost{i}"
    assert config["source"]["switched"]==digest(gate/"delayed.json")
    assert config["source"]["recovered"]==digest(gate/"delayed_replay.json")
    assert config["source"]["switch_fit"]==read(gate/"delayed.json")["final"]
    assert all(x==digest(HERE/(k+".py"))for k,x in config["scripts"].items())
    assert i==spec["seed"]and spec["steps"]==1024 and spec["turns"]==3968
    assert all(x==digest(HERE/(k+".py"))for k,x in spec["scripts"].items())
    assert spec["collect"]==digest(ROOT/f"v2whetstonecpu{i}/collect.json")
    assert spec["sensor"]==digest(ROOT/f"v2rattan{i}/full.json")
    assert spec["guest"]==digest(ROOT/f"v2rattan{i}/full_linked/fit.json")
    assert spec["original"]==read(ROOT/f"v2rattan{i}/full_linked/fit.json")["proof"]["trained"]
    assert audit["identity"]==336 and config["step"]==1024
    assert all(audit[k]==1 for k in ("causal","labels"))
    t["check"].append(dict(seed=i,**{k:spec[k]for k in
        ("guest","collect","sensor","author","tokens","turns","original","shuffle","prefix")},
        serial=audit["identity"],prior=audit["driver"],reading=config["reading"],bank=config["stamp"],
        gate=config["source"]["switch_fit"],settings=stamp(config),digest=digest(check)))
    assert config["aux"]==.25 and config["earlier"]==digest(ROOT/f"v2writelink{i}/linked/check.json")
    assert config["label"]==digest(ROOT/f"v2foreshadow{i}/forecast.i16")
    t["check"][-1].update(forecast=config["label"],targets=config["course"],left=config["earlier"],
                         marked=config["marked"],allocation=config["role_map"])
    available=["linked"]
    for arm in score.ARMS[1:]:
        d=home/arm
        if not (d/"fit.json").is_file():continue
        a,b=read(d/"pre.json"),read(d/"fit.json")
        u,v=a["proof"],b["proof"]
        q=u["plan"]
        assert v["plan"]==q and q["checked"]==digest(check)and q["arm"]==arm
        assert all(q[k]==s for k,s in config.items())
        assert v["origin"]==digest(d/"pre.json")
        assert u["point"]==digest(d/"point100.pt")
        assert u["restart"]==v["restart"]and u["trace"][100:]==v["trace"][:10]
        assert v["trained"]==digest(d/"extra.f32")!=q["entry"]
        assert audit["verified"][arm]["extra"]==q["params"]==(99117 if arm=="gru"else 99132)
        ident=dict(seed=i,arm=arm)
        for leg,rec in enumerate((u,v)):
            assert len(rec["trace"])==(924 if leg else 110)
            for j,(loss,norm,first,good,pieces,drive,verbal,assist,num,n,jobs,tools,effects,empty)in enumerate(rec["trace"]):
                assert all(math.isfinite(x)and x>=0 for x in (loss,norm,first,drive))
                assert 0<=good<=32 and pieces>=30 and 0<num<n and 0<=empty<=n-num
                assert min(jobs,tools,effects)>=0 and max(jobs,tools,effects)<=num
                assert abs(loss-verbal-(0 if arm=="plain"else .25)*assist)<1e-5
                t["steps"].append(dict(**ident,leg=leg,step=1+j+100*leg,loss=loss,norm=norm,
                                       first=first,correct=good,pieces=pieces,drive=drive,language=verbal,forecast=assist,
                                       reported=num,turns=n,job=jobs,tool=tools,effect=effects,idle=empty))
        t["fits"].append(dict(**ident,params=q["params"],initial=q["entry"],anchor=u["anchor"],
             restart=v["restart"],trained=v["trained"],parent=spec["original"],
             seconds=a["seconds"]+b["seconds"],config=stamp(q),checked=q["checked"],file=u["point"],
             pre=v["origin"],fit=digest(d/"fit.json")))
        available.append(arm)
    return available



def collect():
    t=defaultdict(list)
    tok=Tokenizer.from_file(str(ROOT/"v2books/edition1/alphabet.json"))
    for i in (1,2,3):
        home=ROOT/f"v2braid{i}"
        parent=ROOT/f"v2writelink{i}"
        trained=fits(t,i,home)
        valid=[a for a in trained if ((parent if a=="linked"else home)/a/"replay.json").is_file()]
        if not valid:continue
        assert valid[0]=="linked"
        practice=g.views(i,read(ROOT/f"v2foreshadow{i}/deck.json")["stories"])
        mask=read(ROOT/f"v2seafoldcourse{i}/queries.json")["legal"]
        for a in valid:run(t,i,a,parent if a=="linked"else home,tok,mask,practice)
        score.compare(t,i,valid)
    return t


def emit():
    t=collect()
    for label,rows in t.items():
        for j in range(0,len(rows),600):
            report.output(f"braid_{label}_{j//600+1:02d}.csv",rows[j:j+600])
    print("BRAID",{k:len(v)for k,v in t.items()})


if __name__=="__main__":emit()
