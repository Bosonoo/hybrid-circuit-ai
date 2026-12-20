"""Independent applied event audit and all-or-nothing history counts."""
from collections import defaultdict
import sys
from pathlib import Path
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from nickname_world import (SPLITS,CYCLES,STAGES,groups,deck,truth,words,legend,
                            stamp,SHINE,Ask,Response)
from nickname_run import src,tag,valid,mark,code,BLANK,LIMIT,atlas


def reenact(row,tape,abc,d,stage,r,xy):
    a=row
    assert a["stage"]==stage and a["role"]==r and a["index"]==d["asks"].index(r)
    assert a["ticks"]==len(tape)<=LIMIT+8 and tape.shape[1:]==(3,) and mark(tape.tobytes())==a["tape"]
    assert xy==(a["start_x"],a["start_y"])
    world=Ask(abc,d,r,xy)
    assert mark(world.frame().tobytes())==a["frame"]
    b=post=0
    for command in tape:
        if world.done:
            post+=1
            b+=int(np.any(command))
        world.step(command)
    target=truth(d,stage,r)
    other=truth(d,"sham" if stage=="change" else "change",r)
    assert a["expected"]==mark(code(target).tobytes()) and a["answer"]==mark(code(world.send).tobytes())
    assert a["intent"]==(a["planned"]==a["expected"])
    assert a["correct"]==(world.done and world.send==target)
    assert a["delivered"]==(world.done and a["planned"]==a["answer"])
    assert a["other"]==(world.send==other)
    assert a["quiet"]==post and a["extras"]==b
    for x,y in (("press","attempts"),("held","down"),("missed","missed"),("applied","applied"),
                ("dropped","dropped"),("early","early"),("overlap","double"),("wrong","wrong_field"),
                ("submitted","submit"),("end_x","x"),("end_y","y"),("release","release")):
        assert a[x]==getattr(world,y)
    assert a["pending"]==len(world.pending)
    clean=bool(not (world.missed or world.early or world.wrong_field or world.down or
                    world.pending or world.double or b or world.text!=world.send or a["issue"])
               and world.done and world.submit==1 and world.attempts==world.applied==5+int(d["drop"])
               and world.dropped==int(d["drop"]) and post==8)
    assert a["clean"]==clean
    assert a["passed"]==all(a[k] for k in ("correct","intent","read","held_bank","clean","delivered"))
    return world.x,world.y


def verify(root,f,record,abc,d):
    movie=record["movie"]
    assert record["scene"]==stamp(d) and record["trace"]==mark((root/f).read_bytes())
    a=record["answers"]
    cards=record["cards"]
    assert len(a)==15 and len(cards)==3 and record["passed"]==valid(movie,cards,a)
    assert cards[1]["receipt"]!=cards[2]["receipt"]
    with np.load(root/f,allow_pickle=False) as trace:
        assert len(trace.files)==19
        assert movie["action"]==mark(trace["movie"].tobytes()) and movie["still"]==(not trace["movie"].any())
        point=Response(abc,d,0)
        xy=(point.x,point.y)
        begin=xy
        for k,stage in enumerate(STAGES):
            if k>0:
                xy=begin
                assert cards[k]["before"]==a[4]["after"]
            card=cards[k]
            assert card["receipt"]==mark(legend(abc,d,stage,xy).tobytes())
            assert card["ticks"]==len(trace[stage])==SHINE+BLANK
            assert card["tape"]==mark(trace[stage].tobytes()) and card["still"]==(not trace[stage].any())
            fingerprint=card["after"]
            for j,r in enumerate(d["asks"]):
                result=a[5*k+j]
                assert fingerprint==result["before"]
                fingerprint=result["after"]
                xy=reenact(result,trace[stage+str(r)],abc,d,stage,r,xy)
            if k==0:
                begin=xy


def measure(done):
    rows=[v for record in done for v in record["answers"]]
    cards=[v for record in done for v in record["cards"]]
    p=dict(history=len(done),whole=sum(r["passed"] for r in done),n=len(rows))
    for f in ("passed","correct","delivered","intent","clean","read","press","applied","dropped",
              "early","missed","held","pending","submitted","erase","held_bank","wrong","extras"):
        p[f]=sum(int(v[f]) for v in rows)
    for stage in STAGES:
        p[stage]=sum(r["passed"] for r in rows if r["stage"]==stage)
    p["movement"]=sum(not r["movie"]["still"] for r in done)+sum(not r["still"] for r in cards)
    p["repeated"]=sum(r["commits"]!=[2] for r in cards)+sum(r["movie"]["repeated"] for r in done)
    p["lost_blank"]=sum(not r["blank"] for r in cards)+sum(not r["movie"]["held"] for r in done)
    p["drift"]=max(r["drift"] for r in cards)
    changed=[r for r in rows if r["stage"]=="change" and r["role"]!=4]
    p["edited"]=sum(v["passed"] for v in changed)
    p["untouched"]=sum(v["passed"] for v in rows if v["stage"]=="change" and v["role"]==4)
    for f in ("other","opposite","opposite_other","undo","undo_other","erase_other"):
        p[f+"_edit"]=sum(v[f] for v in changed)
    if len(done)==12:
        p["gate"]=bool(p["whole"]>=10 and p["passed"]>=171 and p["delivered"]==p["clean"]==180
                and p["held_bank"]==180 and p["edited"]>=43 and p["untouched"]>=11 and p["sham"]>=57
                and not (p["repeated"] or p["lost_blank"] or p["movement"]) and p["drift"]<=1e-5)
    return p


def emit():
    folds=defaultdict(list)
    entries={}
    prefix={}
    abc,glyphs=atlas(report.DATA)
    worlds=list(groups())
    locked=stamp(worlds)
    for i in (1,2,3):
        for k in (4,1,16):
            for family in ("PD4","GP4"):
                label=tag(family,i,k)
                meta=dict(arm=label,seed=i,form=family,cycles=k)
                sub=Path("v2nickname"+label)
                if not (report.DATA/sub/"settings.json").exists():
                    continue
                c=report.read(sub/"settings.json")
                old=report.read(Path("v2tableaur"+family.lower()+"clock"+str(i)+"paired")/"fit.json")
                assert c["origin"]==old["sha256"] and c["alphabet"]==old["alphabet"]==glyphs
                assert c["program"]==src() and c["deck"]==locked and c["cycles"]==k and c["tag"]==label
                assert c["hand"]["sight"]==old["lens"] and c["first"]==4
                fields={a:v for a,v in c.items() if a not in ("program","hand")}
                folds["settings"].append(dict(**fields,**{"src_"+a:v for a,v in c["program"].items()},
                                               **{"hand_"+a:v for a,v in c["hand"].items()}))
                total=[]
                by_case=defaultdict(list)
                for d in worlds:
                    name=d["label"]+str(d["group"])
                    receipt=sub/(name+".json")
                    if not (report.DATA/receipt).exists():
                        continue
                    record=report.read(receipt)
                    assert record["config"]==stamp(c)
                    verify(report.DATA,sub/(name+".npz"),record,abc,d)
                    mode=d["label"]
                    follows=record["answers"][4]["after"]
                    assert prefix.setdefault((i,family,name),follows)==follows
                    identity=dict(arm=label,letters=mode,task=d["condition"],group=d["group"])
                    total.append(record["passed"])
                    by_case[mode].append(record)
                    folds["histories"].append(dict(**identity,**{a:v for a,v in record.items()
                                            if a not in ("cards","answers","movie")},**{"movie_"+a:v for a,v in record["movie"].items()}))
                    folds["cards"].extend(dict(**identity,**r) for r in record["cards"])
                    for a in record["answers"]:
                        folds["turns_"+label].append(dict(**identity,**a))
                for mode,done in by_case.items():
                    measures=measure(done)
                    folds["panels"].append(dict(**meta,letters=mode,**measures))
                    if len(done)==12:
                        entries[i,family,k,mode]=measures
                if len(total)==24 and (report.DATA/sub/"end.json").exists():
                    end=report.read(sub/"end.json")
                    assert end["history"]==total and end["settings"]==stamp(c)
                    folds["decisions"].append(dict(**meta,complete=sum(total),
                        passed=all(entries[i,family,k,m]["gate"] for m in SPLITS)))
    for (i,f,k,m),entry in entries.items():
        if k!=1 and (i,f,1,m) in entries:
            base=entries[i,f,1,m]
            gain=entry["edited"]-base["edited"]
            keep=entry["sham"]-base["sham"]
            folds["effects"].append(dict(seed=i,form=f,cycles=k,letters=m,change=gain,sham=keep,
                                         close_pass=m=="close" and gain>=12 and keep>=-2))
    for name,rows in folds.items():
        report.output("nickname_"+name+".csv",rows)
    print("NICKNAME",len(folds["histories"]),"histories",len(folds["decisions"]),"decisions")


if __name__=="__main__":
    emit()
