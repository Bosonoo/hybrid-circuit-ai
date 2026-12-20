"""ALMANAC. Six branches and a separate optical actuation test with the same currents."""
from pathlib import Path
import argparse
import copy
import pickle
import sys
import time
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))

from almanac_cases import TASKS,PANEL,examples,sign
from almanac_world import Pad
from almanac_sense import observe,restored,alphabet,labels,array
from almanac_cell import electrodes,output,ARMS,start,step
from almanac_train import (restore,FAMILIES,load,store,signature,digest,raw_weights,verify_parent)
from frieze_fit import receipt,mark

LIMIT=720
ACTIONS=("play","leave")


def settings(cfg,nets):
    return dict(fit=signature(cfg),weights={k:raw_weights(m) for k,m in nets.items()},
                limit=LIMIT,arms=list(ARMS),tasks=list(TASKS),panels=list(PANEL),
                code={k:receipt(k) for k in ("almanac_run","almanac_train","almanac_cell",
                      "almanac_world","almanac_cases","almanac_sense","keyway_world","keyway_cell")})


def comparisons(model,batch,rail,arm):
    x,mask,question,available=batch
    h=model.receive(x,mask)
    other=restored(((h,),))[0][0]
    assert torch.equal(h,other)
    n=len(TASKS)
    branch=h.repeat_interleave(n,0)
    held=array(branch)
    state=model.receive(question,available,branch)
    scores=model.resolve(state,rail,arm)
    signs=output(scores)
    duplicate=model.receive(question,available,other.repeat_interleave(n,0))
    assert torch.equal(state,duplicate) and held==array(branch)
    assert torch.equal(signs,output(model.resolve(duplicate,rail,arm)))
    # Exclude the learned transport while preserving all stored content.
    cut=output(model.resolve(state,rail,arm,True))
    def rows(o):
        return o.view(len(x),n,-1).tolist()
    return dict(origin=array(h),after=array(state),answer=rows(signs),bypass=rows(cut),
                replay=len(branch),g=rows(scores[3].flatten(1)),act=rows(scores[2].sigmoid()),
                stop=rows(scores[1].sigmoid()))


def answers(actor,atlas,nets,panel):
    t=time.monotonic()
    data=list(examples(panel))
    batch,meta=observe(actor,atlas,data,True)
    assert meta["restored"]==len(TASKS)*len(data)
    result={k:comparisons(net,batch,electrodes(actor),k) for k,net in nets.items()}
    target=labels(alphabet(actor),data).view(len(data),len(TASKS),-1)
    counts={k:int((torch.tensor(v["answer"])==target).all(2).all(1).sum()) for k,v in result.items()}
    return dict(panel=panel,sense=meta,receipts=result,counts=counts,seconds=time.monotonic()-t)


def compare(x,y):
    return all(np.array_equal(a,b) for a,b in zip(x,y,strict=True))


def physical(actor,atlas,d,choice,task):
    w=Pad(atlas,d["face"],d["scene"])
    w.show(d["account"])
    rgb=w.show(d["questions"][TASKS.index(task)])
    s=start(actor,rgb,choice)
    log=[]
    repeat=cancelled=stable=0
    twin=None
    stopped=False
    for t in range(LIMIT):
        frame=w.frame()
        if t==2:
            twin,saved=pickle.loads(pickle.dumps((w,s),protocol=5))
        action,s=step(actor,frame,s)
        if t==0:
            # Hidden evaluation fields are changed without changing any pixels.
            alt=copy.deepcopy(w)
            alt.layout=alt.layout[::-1]
            assert np.array_equal(frame,alt.frame())
            other,s2=step(actor,alt.frame(),start(actor,alt.frame(),choice))
            assert np.array_equal(action,other) and compare(s,s2)
        w.step(action)
        log.append(action)
        if twin is not None:
            other,saved=step(actor,twin.frame(),saved)
            assert np.array_equal(action,other) and compare(s,saved)
            twin.step(other)
            assert np.array_equal(twin.frame(),w.frame()) and w.played==twin.played
            repeat+=1
            if repeat==10:
                twin=None
        if w.down and not cancelled:
            alt=copy.deepcopy(w)
            alt.cancel()
            speculative=s
            for _ in range(10):
                other,speculative=step(actor,alt.frame(),speculative)
                alt.step(other)
                assert not other.any() and not alt.down and alt.played==w.played
            cancelled=1
        stopped=bool(s.slot==len(s.order) or s.reject)
        stable=stable+1 if stopped and not w.down and not action.any() else 0
        if stable>=24:
            break
    trace=np.array(log,dtype="<f4")
    assert repeat==10 and bool(cancelled)==bool(w.attempts)
    return trace,dict(played=w.played,attempts=w.attempts,missed=w.missed,held=int(w.down),
                      reject=int(s.reject),restore=repeat,cancel=cancelled,ended=int(stable>=24),
                      raw=int(bool(np.any(trace[:,2]>=.65))),motion=int(bool(np.any(trace[:,:2]))),
                      ticks=len(trace),first=mark(rgb.tobytes()),last=mark(w.frame().tobytes()),
                      sha=mark(trace.tobytes()))


def save_trace(out,values):
    # Individual lengths and hashes are recorded in the trial summary.
    a=np.concatenate(values)
    if out.exists():
        assert out.read_bytes()==a.tobytes()
    else:
        with out.open("xb") as f:
            f.write(a.tobytes())
    return digest(out)


def play(actor,atlas,source,arm,dest):
    now=time.monotonic()
    doc=load(source)
    assert doc["panel"]=="familiar"
    records=[]
    tape=[]
    for d,replies in zip(examples("familiar"),doc["receipts"][arm]["answer"],strict=True):
        for task in ACTIONS:
            raw,row=physical(actor,atlas,d,replies[TASKS.index(task)],task)
            records.append(dict(index=d["index"],task=task,**row))
            tape.append(raw)
    return dict(arm=arm,inputs=digest(source),rows=records,series=save_trace(dest,tape),seconds=time.monotonic()-now)


@torch.inference_mode()
def run(root,family,seed,part):
    actor,atlas,nets,cfg=restore(root,family,seed)
    folder=root/("v2almanac"+family+str(seed))
    folder.mkdir(exist_ok=True)
    cfg_file=folder/"settings.json"
    values=settings(cfg,nets)
    if not cfg_file.exists():
        store(cfg_file,values)
    assert load(cfg_file)==values
    if part in ("answers","all"):
        for panel in PANEL:
            out=folder/(panel+".json")
            if not out.exists():
                z=answers(actor,atlas,nets,panel)
                verify_parent(actor,cfg)
                print(family,seed,panel,z["counts"],round(z["seconds"],2),flush=True)
                store(out,dict(run=digest(cfg_file),**z))
            assert load(out)["run"]==digest(cfg_file)
    if part in ("pad","all"):
        for arm in ARMS:
            out=folder/("pad_"+arm+".json")
            tape=folder/("buttons_"+arm+".private")
            if not out.exists():
                result=play(actor,atlas,folder/"familiar.json",arm,tape)
                verify_parent(actor,cfg)
                print(family,seed,arm,"pad",sum(x["ticks"] for x in result["rows"]),round(result["seconds"],1),flush=True)
                store(out,dict(run=digest(cfg_file),**result))
            assert load(out)["run"]==digest(cfg_file) and digest(tape)==load(out)["series"]


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("root",type=Path)
    cli.add_argument("family",choices=FAMILIES)
    cli.add_argument("seed",type=int,choices=(1,2,3))
    cli.add_argument("--part",choices=("answers","pad","all"),default="all")
    run(**vars(cli.parse_args()))
