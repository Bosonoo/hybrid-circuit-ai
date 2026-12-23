"""RUSHES. Only scores, timings, digests and outcome comparisons leave the lab."""
from collections import defaultdict
from pathlib import Path
import math
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import rushes_totals as score
import rushes_cases as scenes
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
    spec=audit["spec"]
    assert i==spec["seed"]and spec["steps"]==1024 and spec["turns"]==3968
    assert all(x==digest(HERE/(k+".py"))for k,x in spec["scripts"].items())
    assert spec["collect"]==digest(ROOT/f"v2whetstonecpu{i}/collect.json")
    assert spec["sensor"]==digest(ROOT/f"v2rattan{i}/full.json")
    assert spec["guest"]==digest(ROOT/f"v2rattan{i}/full_linked/fit.json")
    assert spec["original"]==read(ROOT/f"v2rattan{i}/full_linked/fit.json")["proof"]["trained"]
    assert audit["steps"]==336 and audit["openings"]>0
    assert all(audit[k]==1 for k in ("causal","unchanged","labels"))
    t["check"].append(dict(seed=i,**{k:spec[k]for k in
        ("guest","collect","sensor","author","tokens","turns","original","shuffle","prefix")},
        serial=audit["steps"],openings=audit["openings"],prior=audit["parent"],digest=digest(check)))
    available=["linked"]
    for arm in score.ARMS[1:]:
        d=home/arm
        if not (d/"fit.json").is_file():continue
        a,b=read(d/"pre.json"),read(d/"fit.json")
        u,v=a["proof"],b["proof"]
        q=u["plan"]
        assert v["plan"]==q and q["checked"]==digest(check)and q["arm"]==arm
        assert all(q[k]==s for k,s in spec.items())
        assert v["origin"]==digest(d/"pre.json")
        assert u["point"]==digest(d/"point100.pt")
        assert u["restart"]==v["restart"]and u["trace"][100:]==v["trace"][:10]
        assert v["trained"]==digest(d/"extra.f32")!=q["entry"]
        assert audit["checks"][arm]["count"]==q["params"]==(115713 if arm=="gru"else 115329)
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


def immediate(t,ident,record,step,tok,mask,practice):
    form,d,k=step
    if form=="retained":
        g.old(t,ident,tok,mask,step,record)
        return
    z=g.reveal(record,tok,mask)
    assert set(z)=={"story",*g.TASK}
    for l in range(12):
        j=k*12+l
        goal=scenes.f.scene(form,j,d)
        stats=g.action(tok,goal,z["story"][l],practice)
        short={"answer_"+key:g.grade.short(z[key][l],goal[key])for key in g.TASK}
        picked={key:stats[key]for key in ("event","rigorous","role","tool","signal","ended",
                    "lines","copied","words","structure","action","spans","shared","exact_copy")}
        t["items"].append(dict(**ident,form=form,j=j,d=d,**picked,**short,
           full=stats["event"]*int(all(short.values())),masked=sum(v[l]["blocked"]for v in z.values()),
           text=stats["fingerprint"],answers=g.c.signature([z[x][l]for x in g.TASK])))


def later(t,ident,record,card,k,grid,tok,mask,practice):
    base=g.reveal(record,tok,mask)
    assert set(base)=={"first","second","aside"}
    past=record["before"]
    assert past==record["aside"]["end"]
    group,count=scenes.rows(card,grid)
    assert count==record["n"]
    fresh=card=="fresh"
    assert set(record["suffix"])==({"natural"}if fresh else set(scenes.MODES))
    if not fresh:assert record["suffix"]["natural"]==record["suffix"]["sham"]
    prefix=stamp({u:record[u]for u in ("first","second","aside")})
    for mode,part in sorted(record["suffix"].items()):
        if mode in ("natural","phrasing","sham"):assert part["before"]==past
        story=g.reveal(part,tok,mask)["story"]
        for l,(j,d)in enumerate(group[:count]):
            init=scenes.f.scene("common",j,d)
            _,ref=scenes.f.interrupted(j,d,k)
            assert (ref is None)==(k==3)
            first,second=[g.quiet(base[x][l])for x in ("first","second")]
            arithmetic=g.grade.short(base["aside"][l],"five")
            opened=1-g.quiet(story[l])
            stats=g.action(tok,ref or init,story[l],practice)
            event=stats["event"]*int(k!=3)
            t["cases"].append(dict(**ident,track="fresh"if fresh else mode,j=j,d=d,
                edit=g.EDITS[k],wanted=int(k<3),quiet1=first,quiet2=second,unexpected=2-first-second,
                aside=arithmetic,opened=opened,decision=int((k!=3)==opened),event=event,
                rigorous=stats["rigorous"]*int(k!=3),whole=first*second*event*arithmetic,leak=int(k==3)*opened,
                **{v:stats[v]for v in ("role","tool","signal","lines","copied","words","ended","structure")},
                history=prefix,state=part["before"],incoming=part["opening"],masked=story[l]["blocked"],
                text=stats["fingerprint"],story=stamp(story[l])))


def evaluate(t,i,arm,home,tok,mask,practice,dev="cpu"):
    key=dict(seed=i,arm=arm)
    folder=home/arm/dev
    a,b=[read(folder/(k+".json"))for k in ("exam","replay")]
    z=a["proof"]
    assert z==b["proof"] and z["seed"]==i and z["family"]==arm and z["device"]==dev
    assert z["run"]==digest(HERE/"rushes_run.py")and z["worlds"]==digest(HERE/"rushes_cases.py")
    assert z["earlier"]==digest(ROOT/f"v2foreshadow{i}/branches.json")
    assert z["trials"]==digest(ROOT/f"v2seafoldcourse{i}/queries.json")
    check,=[x for x in t["check"]if x["seed"]==i]
    assert z["checker"]==check["digest"]and z["parent"]==check["prior"]and z["projection"]==check["original"]
    if arm!="linked":
        fit,=score.select(t,"fits",i,arm)
        assert fit["fit"]==z["training"] and fit["trained"]==z["change"] and fit["params"]==z["extra"]
    else:assert z["training"]is None
    resume=z["restart"]
    assert digest(folder/"pending.npz")==resume["file"]
    with np.load(folder/"pending.npz",allow_pickle=False)as m:
        assert freeze(torch.from_numpy(m["prev"]))==resume["before"]
        assert freeze(torch.from_numpy(m["draws"]))==resume["draws"]
    assert len(z["items"])==34
    def fetch(step):
        filename="%s_%d_%d.json"%step
        path=folder/filename
        assert digest(path)==z["items"][filename]
        t["proofs"].append(dict(**key,kind=step[0],d=step[1],grid=step[2],digest=z["items"][filename]))
        return read(path)
    for step in scenes.FAMILY:
        immediate(t,key,fetch(step),step,tok,mask,practice)
    for step in scenes.GRIDS:
        if step[0]=="phrasing":continue
        v=fetch(step)
        if step==("standard",0,0):
            assert resume["before"]==v["before"]
            assert resume["suffix"]==stamp(v["suffix"]["natural"])
        later(t,key,v,*step,tok,mask,practice)
    t["runs"].append(dict(**key,params=z["all"],state=z["columns"],steps=z["ticks"],
                parent=z["parent"],head=z["change"],model=z["net"],deck=z["deck"],prior=z["checker"],
                trial=z["trials"],more=z["earlier"],exam=digest(folder/"exam.json"),replay=digest(folder/"replay.json"),
                before=resume["before"],suffix=resume["suffix"],file=resume["file"],setup=a["setup"],
                elapsed=a["seconds"],again=b["seconds"],device=dev))
    score.table(t,i,arm)


def study(t,i,tok):
    home=ROOT/f"v2rushes{i}"
    trained=fits(t,i,home)
    valid=[a for a in trained if (home/a/"cpu/replay.json").is_file()]
    if not valid:return
    practice=g.views(i,read(ROOT/f"v2foreshadow{i}/deck.json")["stories"])
    mask=read(ROOT/f"v2seafoldcourse{i}/queries.json")["legal"]
    for a in valid:evaluate(t,i,a,home,tok,mask,practice)
    if len(valid)==len(score.ARMS):score.contrast(t,i)


def emit():
    t=defaultdict(list)
    tok=Tokenizer.from_file(str(ROOT/"v2books/edition1/alphabet.json"))
    for i in (1,2,3):study(t,i,tok)
    for label,rows in t.items():
        for j in range(0,len(rows),600):
            report.output(f"rushes_{label}_{j//600+1:02d}.csv",rows[j:j+600])
    print("RUSHES",{k:len(v)for k,v in t.items()})


if __name__=="__main__":emit()
