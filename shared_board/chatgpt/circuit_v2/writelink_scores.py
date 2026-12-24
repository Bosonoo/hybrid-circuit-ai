"""WRITELINK. Only scores, timings, digests and outcome comparisons leave the lab."""
from collections import defaultdict
from pathlib import Path
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import writelink_totals as score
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
        assert audit["verified"][arm]["extra"]==q["params"]==(44272 if arm=="gru"else 45952)
        ident=dict(seed=i,arm=arm)
        for leg,rec in enumerate((u,v)):
            assert len(rec["trace"])==(924 if leg else 110)
            for j,(loss,norm,first,good,pieces,drive)in enumerate(rec["trace"]):
                assert all(math.isfinite(x)and x>=0 for x in (loss,norm,first,drive))
                assert 0<=good<=32 and pieces>=30
                t["steps"].append(dict(**ident,leg=leg,step=1+j+100*leg,loss=loss,norm=norm,
                                       first=first,correct=good,pieces=pieces,drive=drive))
        t["fits"].append(dict(**ident,params=q["params"],initial=q["entry"],anchor=u["anchor"],
             restart=v["restart"],trained=v["trained"],parent=spec["original"],
             seconds=a["seconds"]+b["seconds"],config=stamp(q),checked=q["checked"],file=u["point"],
             pre=v["origin"],fit=digest(d/"fit.json")))
        available.append(arm)
    return available


def grade(t,key,rec,form,d,tok,mask,practice):
    rows=g.reveal(rec,tok,mask)
    sets={"name","story"}
    if form=="return":
        sets.update(("job","hello"))
        if key["arm"]=="twice":
            assert rec["copy"]==rec["story"]
            sets.update(("copy","swap"))
    assert set(rows)==sets
    for l in range(12):
        j=l+12*int(form=="far")
        ref=g.cases.scene("common"if form=="return"else form,j,d)
        for mode in (("story","swap")if "swap"in sets else("story",)):
            generated=rows[mode][l]
            stats=g.action(tok,ref,generated,practice)
            chosen=g.c.name(generated["text"],ref["setup"]+" "+ref["ask"][0])
            name=stats["own"]*g.grade.short(rows["name"][l],chosen)if mode=="story"else 0
            job=hello=0
            blocked=generated["blocked"]
            if mode=="story":blocked+=rows["name"][l]["blocked"]
            if form=="return":
                job=g.grade.short(rows["job"][l],ref["job"])
                hello=g.grade.short(rows["hello"][l],"hello")
                blocked+=rows["job"][l]["blocked"]+rows["hello"][l]["blocked"]
            pick={k:stats[k]for k in score.METRICS if k not in ("name","job","hello","complete","masked")}
            t["items"].append(dict(**key,form=form if mode=="story"else"transfer",j=j,d=d,
                **pick,name=name,job=job,hello=hello,complete=name*job*hello*stats["event"],masked=blocked,
                write=round(1.e6*rec["story_post"]["permission"][l]),
                fingerprint=stats["fingerprint"],names=stamp(rows["name"][l])if mode=="story"else"none"))


def run(t,i,a,home,tok,mask,practice):
    path=home/a
    identity=dict(seed=i,arm=a)
    x=read(path/"exam.json")
    y=read(path/"replay.json")
    proof=x["proof"]
    assert y["proof"]==proof and proof["seed"]==i and proof["arm"]==a
    assert proof["check"]==digest(home/"linked/check.json")
    assert all(v==digest(HERE/(k+".py"))for k,v in proof["scripts"].items())
    assert proof["trained"]==(None if a=="linked"else digest(path/"fit.json"))
    q=proof["restart"]
    assert q["proof"]==digest(path/"pending.npz")
    with np.load(path/"pending.npz",allow_pickle=False)as z:
        assert freeze(torch.from_numpy(z["values"]))==q["state"]
        assert freeze(torch.from_numpy(z["numbers"]))==q["stream"]
    batch={}
    for name,value in sorted(proof["panels"].items()):
        item=path/(name+".json")
        assert value==digest(item)
        rec=read(item)
        batch[name]=rec
        f,slot=name.rsplit("_",1)
        d=int(slot)
        if f=="retained":g.old(t,identity,tok,mask,(f,0,d),rec)
        else:grade(t,identity,rec,f,d,tok,mask,practice)
        t["proofs"].append(dict(**identity,part=f,grid=d,digest=value))
    assert batch["return_0"]["story_post"]["acquired"]==q["state"]
    if a=="twice":
        for d in range(4):
            assert batch["return_"+str(d)]["source"]==batch["return_"+str(d^2)]["story_post"]["drive"]
    assert len(batch)==14
    t["runs"].append(dict(**identity,params=proof["total"],state=proof["width"],steps=proof["steps"],
              parent=proof["parent"],head=proof["head"],model=proof["net"],deck=proof["deck"],
              prior=proof["check"],bank=proof["bank"],settings=proof["configuration"],
              exam=digest(path/"exam.json"),replay=digest(path/"replay.json"),
              before=q["state"],file=q["proof"],setup=x["setup"],elapsed=x["seconds"],again=y["seconds"]))
    score.table(t,i,a)


def study(t,i,tok):
    home=ROOT/f"v2writelink{i}"
    trained=fits(t,i,home)
    valid=[a for a in trained if (home/a/"replay.json").is_file()]
    if not valid:return
    practice=g.views(i,read(ROOT/f"v2foreshadow{i}/deck.json")["stories"])
    mask=read(ROOT/f"v2seafoldcourse{i}/queries.json")["legal"]
    for a in valid:run(t,i,a,home,tok,mask,practice)
    score.compare(t,i,valid)


def emit():
    t=defaultdict(list)
    tok=Tokenizer.from_file(str(ROOT/"v2books/edition1/alphabet.json"))
    for i in (1,2,3):study(t,i,tok)
    for label,rows in t.items():
        for j in range(0,len(rows),600):
            report.output(f"writelink_{label}_{j//600+1:02d}.csv",rows[j:j+600])
    print("WRITELINK",{k:len(v)for k,v in t.items()})


if __name__=="__main__":emit()
