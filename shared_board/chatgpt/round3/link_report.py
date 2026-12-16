"""Public R3LINK scorer. Score actual utterances and rendered movements."""
from pathlib import Path
from types import SimpleNamespace
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from link_test import (CODE,OUT,SPEECH,STEPS,course,read,check_fit,check_parts,
                       World,TURN,SALTS,PANELS,PAIRS,retained,OTHER_SEEDS,proof)
from topic_report import check,exact,write
from ink_report import SIDE,TOUCH,STOP,HORIZON,replay,geometry


def judge_turn(record,w):
    i=record["turn"]
    assert all(len(v)==PAIRS*2 for k,v in record.items() if k!="turn")
    speech=np.array([reply==target and not limit for reply,limit,target in zip(
        record["utterance"],record["limit"],w.target(i),strict=True)])
    film=record["film"]
    assert all(a or not set(x)-{str(STOP)} for a,x in zip(record["go"],film,strict=True))
    pos=torch.tensor(record["cursor"])
    assert pos.min()>=0 and pos.max()<SIDE
    # Recompute both arm positions and all marks including the timeouts.
    from ink_world import STEPS as vectors
    table=np.array(vectors+((0,0),(0,0)))
    motions=np.array([list(map(int,s)) for s in film])
    assert motions.shape==(PAIRS*2,HORIZON)
    end=pos.numpy().copy()
    for command in motions.T:
        end=(end+table[command]).clip(0,SIDE-1)
    assert np.array_equal(end,record["end"])
    silent=np.array([str(TOUCH) not in r for r in film])
    issued=np.array(record["go"])
    return speech,silent,issued


def score_drawing(w,record,exchange=False):
    i=record["turn"]
    assert i in (3,6,7)
    card=(torch.arange(2*PAIRS)//PAIRS)
    if i==7:
        card=1-card
    photo=w.cards[torch.arange(2*PAIRS),card]
    if exchange:
        photo=photo.roll(PAIRS,0)
    p=photo[:,1].flatten(1).argmax(-1)
    start=torch.stack((p%SIDE,p//SIDE),1)
    motor=SimpleNamespace(start=torch.tensor(record["cursor"]),paths=start[:,None])
    flags,mark,_,_,_=replay(record["film"],motor,"open")
    return geometry(flags,mark,photo[:,0])


def pair(b):
    return b.reshape(2,PAIRS).min(0)


def individual(b):
    return b.reshape(2,PAIRS).mean(0)


def judge(data,w):
    assert data["proof"]==w.proof and 0<=data["different"]<=2*PAIRS
    main,swap,zap=data["main"],data["exchanged"],data["erased"]
    assert [v["turn"] for v in main]==list(range(len(TURN)))
    assert [v["turn"] for v in swap]==[2,3] and zap["turn"]==3
    assert main[0]["cursor"]==w.cursor.tolist()
    assert all(m["end"]==n["cursor"] for m,n in zip(main,main[1:]))
    assert swap[0]["cursor"]==main[2]["cursor"] and swap[1]["cursor"]==swap[0]["end"]
    assert zap["cursor"]==main[3]["cursor"]
    out={}
    quiet=[]
    joint=np.ones(PAIRS,dtype=bool)
    for i,r in enumerate(main):
        label=TURN[i]
        correct,unused,act=judge_turn(r,w)
        out[label+"_spoken"]=individual(correct)
        out[label+"_quiet"]=individual(unused)
        out[label+"_activation"]=individual(act)
        if i==2:
            out["visual"]=pair(correct)
            joint &= out["visual"]
        if i in (3,6,7):
            m=score_drawing(w,r)
            out[label+"_paired"]=pair(m["success1"])
            out[label+"_exact"]=pair(m["exact"])
            out[label+"_finish"]=individual(m["finished"])
            out[label+"_coverage"]=individual(m["coverage1"])
            out[label+"_stray"]=individual(m["stray1"])
            joint &= pair(m["success1"]&correct)
        elif i not in (5,8):
            quiet.append(unused)
    out["joint"]=joint
    out["other_quiet"]=individual(np.stack(quiet).mean(0))
    original=pair(judge_turn(swap[0],w)[0])
    judge_turn(swap[1],w)
    judge_turn(zap,w)
    n=2*PAIRS
    donor=np.array([reply==w.rows[(i+PAIRS)%n][2][1] and not limit
                    for i,(reply,limit) in enumerate(zip(swap[0]["utterance"],swap[0]["limit"],strict=True))])
    out["donor_visual"]=pair(donor)
    out["donor_draw"]=pair(score_drawing(w,swap[1],True)["success1"])
    out["cross_visual_cost"]=out["visual"]*1.-original
    out["cross_draw_cost"]=out["first_paired"]*1.-pair(score_drawing(w,swap[1])["success1"])
    out["erase_cost"]=out["first_paired"]*1.-pair(score_drawing(w,zap)["success1"])
    return out


def carry(tag,checkup,panels):
    old=read(OUT/SPEECH,"test_"+tag[1]+".json")
    base=old[tag[0]+"Z"]["retained"]
    out=dict(model=tag[0],seed=int(tag[1]))
    assert checkup.keys()==panels.keys() and base.keys()==panels.keys()
    errors=[]
    for key,p in panels.items():
        c=checkup[key]
        assert c["proof"]==proof(p)==old["proof"][key]
        assert c["total"]==sum(map(len,p))
        check(c["data"],p)
        check(base[key],p)
        out[key+"_quiet"]=100*(1-c["issued"]/c["total"])
        if out[key+"_quiet"]<99:
            errors.append(key+"_quiet")
    for panel,measure,key in (("five","name","name"),("five","cup","cup"),("five","draw","draw"),
                 ("mixed","known","known"),("two","ordinary","ordinary"),("two","new_words","varied"),
                 ("more","name","invented"),("more","draw","invented_draw")):
        original=exact(base[panel],measure)
        value=exact(checkup[panel]["data"],measure)
        out[key]=value
        out[key+"_change"]=value-original
        if value<original-3:
            errors.append(key)
    return dict(**out,passed=int(not errors),failed="|".join(errors))


GATES=dict(visual=80,first_paired=80,changed_paired=80,neighbour_paired=80,
            first_spoken=80,changed_spoken=80,neighbour_spoken=80,
            retired_quiet=90,unseen_quiet=90,retired_spoken=80,unseen_spoken=80,
            other_quiet=90,joint=60,donor_visual=75,donor_draw=75,
            cross_visual_cost=50,cross_draw_cost=50,erase_cost=50)


def report(code=CODE,updates=STEPS,training=course,groups=PANELS,salts=SALTS,world=World):
    torch.set_num_threads(1)
    root=OUT/code
    panels=retained(OTHER_SEEDS)
    exams={f"{s}_{p}":world(s,p) for s in salts for p in groups}
    rows=[]
    typical=[]
    intervals=[]
    for seed in range(1,4):
        fits=check_fit(seed,code,updates,training)
        for f in "CG":
            tag=f+str(seed)
            data=read(root,tag+"_test.json")
            assert data["tag"]==tag and set(exams)==data["trials"].keys()
            check_parts(data["identity"],fits[tag])
            regular=carry(tag,data["controls"],panels)
            typical.append(regular)
            for label,w in exams.items():
                d=dict(model=f,seed=seed,salt=w.salt,style=w.style)
                scores=judge(data["trials"][label],w)
                pct={}
                rng=np.random.default_rng(4283+w.salt)
                ids=rng.multinomial(PAIRS,np.full(PAIRS,1/PAIRS),size=2000)
                for k,value in scores.items():
                    pct[k]=float(100*value.mean())
                    lo,hi=np.percentile(100.*(ids @ value)/PAIRS,[2.5,97.5])
                    intervals.append(dict(**d,metric=k,rate=pct[k],lo=lo,hi=hi))
                fail=[k for k,limit in GATES.items() if pct[k]<limit]
                rows.append(dict(**d,**pct,passed=int(not fail),failed="|".join(fail)))
            print(tag,"retention",regular["passed"],"passes",
                [r["style"] for r in rows[-len(exams):] if r["passed"]],flush=True)
    write(root/"retention.csv",typical)
    write(root/"per_panel.csv",rows)
    write(root/"intervals.csv",intervals)


if __name__=="__main__":
    report()
