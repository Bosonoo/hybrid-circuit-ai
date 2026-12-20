"""SIGNPOSTR. Two trace rules on the original and newly sealed cards."""
import argparse
from pathlib import Path
import sys
import json
import time

sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
import numpy as np

from signpost_world import PANEL,stamp,FEEDBACK,COUNT,fingerprint
from signpost_train import restore as original,directory as parent,signature,store,digest,raw_weights
from signpost_run import (TRIALS,WAIT,QUIET,arrange,duplicate,rewrite,proof,wait_for_mark,
                          signal,run_board,save)
from signpost_grade import N,board,result
from signpostr_train import SEAL,restore,KINDS,directory
from signpostr_world import select,SPLITS

ARMS=("original","contrast")


def read(p):
    return json.loads(p.read_bytes())


def metadata(root,kind,i):
    q=directory(root,kind,i)
    prior=parent(root,kind,i)
    a,b=[read(x/"result.json") for x in (prior,q)]
    for key in ("model","hand","count","state","course","holdout","batch","lr","steps"):
        assert read(q/"settings.json")[key]==read(prior/"settings.json")[key]
    assert a["course"]==b["course"]
    return dict(kind=kind,seed=i,fit=digest(q/"result.json"),original=digest(prior/"result.json"),
                course=a["course"],original_test=digest(prior/"exam.json"),fresh=SEAL,
                program=digest(Path(__file__)),tests=list(TRIALS),arms=list(ARMS),decks=list(SPLITS),
                runner=digest(Path(__file__).with_name("signpost_run.py")),
                checker=digest(Path(__file__).with_name("signpost_grade.py")))


def trial(net,hand,mode,split):
    scene=mode if mode in PANEL else "single"
    world=select(scene,split)
    pos,rounds,end,y,order=world
    n=len(pos)
    s=net.initial(n)
    body=(pos.copy(),np.zeros(n,bool),s)
    waves={}
    card={}
    for j,(icons,loc,targets) in enumerate(rounds):
        name="pick"+str(j)
        body,view=run_board(net,hand,body,icons,loc,name,waves)
        actual=waves[name+"_actual"]
        if j==0:
            for suffix in ("drive","raw"):
                matrix=waves[name+"_"+suffix]
                assert np.array_equal(matrix[:,::2],matrix[:,1::2])
            assert np.array_equal(actual[::2],actual[1::2])
            assert not waves[name+"_q"].any()
        # Outcomes are computed only *after* the learner's action.
        success=(actual==targets)
        mark=FEEDBACK[(success^(mode=="opposite")).astype(int)].copy()
        mark[actual<0]=0
        if mode=="missing":
            mark.fill(0)
        span=WAIT if mode=="delay" else QUIET
        before=proof(body[-1])
        body=wait_for_mark(net,hand,body,span)
        assert before==proof(body[-1])
        body,evidence=signal(net,hand,body,mark)
        card[name]=dict(**view,feedback=evidence,wait=span)
    x,down,s=body
    alternate=rewrite(s,mode)
    assert torch.equal(alternate.held,s.held) and torch.equal(alternate.eligibility,s.eligibility)
    if mode in ("sham","restart"):
        assert proof(s)==proof(alternate)
    for k in (0,1):
        name="again"+str(k)
        t=arrange(rounds[0][0],order^k)
        old=proof(alternate)
        branch=x.copy(),down.copy(),duplicate(alternate)
        _,card[name]=run_board(net,hand,branch,t,end,name,waves)
        assert old==proof(alternate)
    return waves,dict(deck=scene,scene=fingerprint(world),memory=proof(s),continued=proof(alternate),
                      cards=card)

def score(kind,bundle,wave,split):
    scene=kind if kind in PANEL else "single"
    initial,cards,last,truth,order=world=select(scene,split)
    assert bundle["scene"]==fingerprint(world)
    stages={}
    x=initial
    valid=np.ones(N,bool)
    for j,(drawings,loc,y) in enumerate(cards):
        code="pick"+str(j)
        d=bundle["cards"][code]
        x,h=board(d,wave,x,drawings,loc,y,code)
        if not j:
            for k in ("drive","raw"):
                path=wave[code+"_"+k]
                assert np.array_equal(path[:,::2],path[:,1::2])
            assert np.array_equal(h["hit"][::2],h["hit"][1::2])
            assert h["preferred"].sum()==COUNT
        valid&=h["valid"]
        mark=FEEDBACK[(h["correct"]^(kind=="opposite")).astype(int)].copy()
        mark[h["hit"]<0]=0
        if kind=="missing":
            mark.fill(0)
        assert d["feedback"]["display"]==stamp(mark) and d["feedback"]["largest"]<=1.00001
        assert d["wait"]==(WAIT if kind=="delay" else QUIET)
        stages[code]=h
    read=[]
    for i in (0,1):
        key="again"+str(i)
        layout=order^i
        icons=arrange(cards[0][0],layout)
        _,h=board(bundle["cards"][key],wave,x,icons,last,truth^layout,key)
        h["donor"]=h["valid"]&(h["hit"]!=h["target"])
        read.append(h)
        stages[key]=h
    side=np.stack([z["choose"] for z in read])
    pair=lambda flag:flag.reshape(COUNT,2).all(1)
    expected=valid&read[0]["correct"]&read[1]["correct"]
    switched=valid&read[0]["donor"]&read[1]["donor"]
    proposed=read[0]["preferred"]&read[1]["preferred"]
    aimed=read[0]["motor"]&read[1]["motor"]
    both=pair(expected)
    donation=pair(switched)
    assert not (both&donation).any()
    stats=dict(groups=COUNT,starts=N,trials=len(stages)*N,initial=int(stages["pick0"]["correct"].sum()),
               acquired=int(valid.sum()),valid_pairs=int(pair(valid).sum()),
               chosen=int(proposed.sum()),choice_groups=int(pair(proposed).sum()),
               preserved=int((side[0]!=side[1]).sum()),executed=int(aimed.sum()),
               same=int(read[0]["correct"].sum()),reversed=int(read[1]["correct"].sum()),
               individuals=int(expected.sum()),complete=int(both.sum()),adoption=int(donation.sum()),
               held=int(sum(r["held"].sum() for r in stages.values())),
               off=int(sum(r["quiet"].sum() for r in stages.values())),
               extra=int(sum((r["press"]>1).sum() for r in stages.values())),
               out=int(sum(r["stray"].sum() for r in stages.values())),
               unmasked=int(sum(r["prior"].sum() for r in stages.values())),
               mark_drive=sum(u["feedback"]["pre"] for u in bundle["cards"].values() if "feedback" in u))
    pairs=dict(complete=both,adoption=donation,eligible=pair(valid),selected=pair(proposed),
              executed=pair(aimed),first=pair(stages["pick0"]["valid"]))
    return stats,stages,pairs


def paths(root,kind,seed,name,split,arm):
    q=directory(root,kind,seed)
    if split=="old" and arm=="original":
        return parent(root,kind,seed)/(name+".json")
    return q/(arm+"_"+split+"_"+name+".json")


def check(doc,f,cfg,arm,split,mode):
    assert doc["mode"]==mode and digest(f.with_suffix(".npz"))==doc["trace"]
    if split=="old" and arm=="original":
        assert digest(f)==read(f.parent/"exam.json")["trials"][mode]
    else:
        assert doc["config"]==signature(cfg) and doc["split"]==split and doc["arm"]==arm
    with np.load(f.with_suffix(".npz"),allow_pickle=False) as b:
        data={k:b[k] for k in b.files}
    assert stamp(*(data[k] for k in sorted(data)))==doc["evidence"]
    return score(mode,doc["inputs"],data,split)


@torch.inference_mode()
def run(root,kind,i):
    p=directory(root,kind,i)
    cfg=metadata(root,kind,i)
    dest=p/"conditions.json"
    if not dest.exists():
        store(dest,cfg)
    assert read(dest)==cfg
    markers={}
    for arm in ARMS:
        which=restore if arm=="contrast" else original
        net,hand,fit=which(root,kind,i)
        before=[raw_weights(u) for u in (net,hand)]
        for split in SPLITS:
            proofset={}
            active={}
            for mode in TRIALS:
                f=paths(root,kind,i,mode,split,arm)
                if not f.exists():
                    assert f.parent==p
                    start=time.monotonic()
                    waves,log=trial(net,hand,mode,split)
                    ref=save(f.with_suffix(".npz"),waves)
                    key=stamp(*(waves[k] for k in sorted(waves)))
                    store(f,dict(config=signature(cfg),split=split,arm=arm,mode=mode,
                          inputs=log,trace=ref,evidence=key,seconds=time.monotonic()-start))
                doc=read(f)
                stats,_,_=check(doc,f,cfg,arm,split,mode)
                active[mode]=stats
                proofset[mode]=doc["evidence"]
                markers[arm+"_"+split+"_"+mode]=digest(f)
            assert all(proofset[m]==proofset["single"] for m in ("sham","restart","delay"))
            print("SIGNPOSTR",kind,i,arm,split,result(active),flush=True)
        assert before==[raw_weights(u) for u in (net,hand)]
    expected=dict(config=signature(cfg),trials=markers)
    target=p/"exam.json"
    if not target.exists():
        store(target,expected)
    assert read(target)==expected


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("root",type=Path)
    p.add_argument("seed",type=int,choices=(1,2,3))
    args=p.parse_args()
    for method in KINDS:
        run(args.root,method,args.seed)
