"""SIGNPOST. Drive the simulated device and record the actual output currents."""
from pathlib import Path
import sys
import argparse
import time
from hashlib import sha256

sys.path.insert(0,str(Path(__file__).resolve().parent))
import json
import numpy as np
import torch
from signpost_world import (PANEL,make,lock,fingerprint,frame,FEEDBACK,stamp,advance,
    score_position,CAP,COUNT)
from signpost_train import KINDS,directory,restore,signature,digest,store,LOCK,atomic,raw_weights
from signpost_cell import State,see

TRIALS=(*PANEL,"missing","opposite","sham","exchange","erase","restart")
WAIT=12
QUIET=1


def config(p):
    return dict(deck=LOCK,conditions=list(TRIALS),times=[WAIT,QUIET],
            program=digest(Path(__file__)),fit=digest(p/"result.json"))


def arrange(tiles,order):
    return tiles[np.arange(len(tiles))[:,None],order[:,None]^np.arange(2)]


def duplicate(state):
    return State(*(t.clone() for t in state))


def rewrite(s,mode):
    if mode=="restart":
        from galley_run import replay
        return State(*replay(tuple(s)))
    if mode in ("exchange","sham"):
        order=torch.arange(len(s.memory))^int(mode=="exchange")
        return State(s.memory[order],s.eligibility,s.held)
    if mode=="erase":
        return State(torch.zeros_like(s.memory),s.eligibility,s.held)
    return s


def proof(s):
    return stamp(*[x.numpy() for x in s])


def wait_for_mark(net,hand,body,delay):
    xy,down,state=body
    for _ in range(delay):
        command,state,_,_=net.tick(hand,frame(xy,down),state)
        assert not torch.count_nonzero(command)
        xy,down=advance(xy,down,command.numpy())
    return xy,down,state


def signal(net,hand,body,feedback):
    x,down,s=body
    before=proof(s)
    rgb=frame(x,down,flash=feedback)
    actual=see(rgb)[5].numpy()
    assert np.array_equal(actual,feedback.reshape(len(x),-1))
    motion,s,prior,_=net.tick(hand,rgb,s)
    assert not motion.any()
    assert not s.held.any()
    assert not s.eligibility[torch.from_numpy(actual.any(1))].any()
    difference=float(s.memory.abs().max())
    assert difference<=1.00001
    return (x.copy(),down.copy(),s),dict(was=before,after=proof(s),pre=int((prior[:,2]>=.65).sum()),
                                      display=stamp(feedback),largest=difference)


def run_board(net,hand,body,icons,pos,prefix,data):
    x,down,s=body
    assert not down.any()
    live=np.ones(len(x),bool)
    made=np.full(len(x),-1,np.int64)
    raw=[]
    issued=[]
    start=proof(s)
    for t in range(CAP+1):
        visible=live & (t<CAP)
        rgb=frame(x,down,icons,pos,visible)
        if t==0:
            image=stamp(rgb)
            seen,sites,present,point,_,_,_=see(rgb)
            assert np.array_equal(seen.numpy(),icons) and np.array_equal(sites.numpy(),pos)
            assert np.array_equal(point.numpy(),x) and present.all()
        move,s,prior,v=net.tick(hand,rgb,s)
        if t==0:
            choice=s.held.argmax(1).numpy()
            data[prefix+"_q"]=v.numpy().copy()
            assert np.array_equal(choice,v.argmax(1).numpy())
        assert not move[~torch.from_numpy(visible)].any()
        a=move.numpy()
        raw.append(prior.numpy())
        issued.append(a)
        x,new=advance(x,down,a)
        edge=new&~down
        assert not (edge&~live).any()
        side=score_position(pos,x)
        made[edge]=side[edge]
        live[edge]=False
        down=new
    assert not s.held.any() and not down.any()
    data[prefix+"_drive"]=np.stack(issued)
    data[prefix+"_raw"]=np.stack(raw)
    data[prefix+"_actual"]=made
    data[prefix+"_xy"]=x
    return (x,down,s),dict(before=start,pixels=image,after=proof(s),
                    proposals=stamp(choice),landed=stamp(made))


def trial(net,hand,mode):
    scene=mode if mode in PANEL else "single"
    world=make(scene)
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


def save(p,arrays):
    def put(out):
        with out.open("xb") as f:
            np.savez_compressed(f,**arrays)
    if not p.exists():
        atomic(p,put)
    with np.load(p,allow_pickle=False) as content:
        assert set(content.files)==set(arrays)
        for k,x in arrays.items():
            assert np.array_equal(x,content[k])
    return digest(p)


@torch.inference_mode()
def run(root,kind,i):
    net,hand,fit=restore(root,kind,i)
    p=directory(root,kind,i)
    cfg=config(p)
    settings=p/"conditions.json"
    if not settings.exists():
        store(settings,cfg)
    assert json.loads(settings.read_bytes())==cfg and signature(lock())==LOCK
    start=time.monotonic()
    reference={}
    for mode in TRIALS:
        f=p/(mode+".json")
        data=f.with_suffix(".npz")
        if not f.exists():
            t=time.monotonic()
            raw,entry=trial(net,hand,mode)
            blob=save(data,raw)
            store(f,dict(config=signature(cfg),mode=mode,inputs=entry,trace=blob,
                         evidence=stamp(*(raw[k] for k in sorted(raw))),seconds=time.monotonic()-t))
        note=json.loads(f.read_bytes())
        assert note["config"]==signature(cfg) and digest(data)==note["trace"]
        if mode=="single":
            prior=note
        if mode in ("sham","restart","delay"):
            assert note["evidence"]==prior["evidence"]
            assert note["inputs"]["memory"]==prior["inputs"]["memory"]
        if mode in ("missing","opposite","exchange","erase"):
            assert note["inputs"]["cards"]["pick0"]["after"]==prior["inputs"]["cards"]["pick0"]["after"]
        reference[mode]=digest(f)
        print("SIGNPOST",kind,i,mode,round(time.monotonic()-start,2),flush=True)
    assert raw_weights(net)==json.loads((p/"result.json").read_bytes())["parameters"]
    assert raw_weights(hand)==fit["hand"]
    result=dict(config=signature(cfg),trials=reference)
    if not (p/"exam.json").exists():
        store(p/"exam.json",result)
    assert json.loads((p/"exam.json").read_bytes())==result


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    a=cli.parse_args()
    for kind in KINDS:
        run(a.root,kind,a.seed)
