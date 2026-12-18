"""Which picture currents actually interfere with earlier answers?

Only through generated character histories. These interventions use known turn
boundaries and must never be wired into the policy as a memory solution.
"""
import argparse
from contextlib import contextmanager
from functools import partial
from pathlib import Path
import json
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))

import torch
import assembly
import checkpoint as ck
from core import Core
import recall_test as r
import release
from trainer import now
from visit_full import fp


CONDITIONS=("base","no_reset","no_write","spare0","spare1","spare2","spare3")
EXPECTED="Okay, your picture is a small left square going right."


class Meter:
    def __init__(self):
        self.write=[]
        self.erase=[]

    def __call__(self,write,reset):
        self.write.append(write)
        self.erase.append(reset)

    def analyse(self,early):
        write=torch.stack(self.write,1).double()
        erase=torch.stack(self.erase,1).double().unsqueeze(-1)
        assert bool(((0<=write)&(write<=1.000001)).all())
        assert bool(((0<=erase)&(erase<=1.)).all())
        keep=(1.-write).cumprod(1)
        resist=(1.-erase).cumprod(1)
        links=early.links.double().view(-1,4,64,24)
        rows=[]
        for name,start in (("familiar",0),("unfamiliar",r.N)):
            loc=slice(start,start+r.N)
            g=links[loc]
            variance=(g-g.mean(0)).square().sum(-1)
            denom=variance.sum((0,2))
            def survival(retained):
                x=(variance[:,None]*retained[loc].square()).sum((0,3))
                return x/denom.clamp_min(1.e-18)
            W=survival(keep)
            R=survival(resist)
            both=survival(keep*resist)
            for q in range(4):
                loss=torch.cat((torch.ones(1),W[:-1,q]))-W[:,q]
                rows.append(dict(part=name,bank=q,ticks=write.shape[1],
                    signal=float(denom[q]),defined=bool(denom[q]>1.e-18),
                    write_fraction=float(W[-1,q]),reset_fraction=float(R[-1,q]),
                    combined=float(both[-1,q]),max_write_loss=float(loss.max()),
                    peak_tick=int(loss.argmax()),max_reset=float(erase[loc,:,q].max())))
        return rows


@contextmanager
def monitor(model):
    # This direct experiment always supplies real character indices.
    # RailCore forwards them to Core.memory unchanged.
    meter=Meter()
    assert "memory" not in vars(model)
    model.memory=partial(Core.memory,model,observe=meter)
    try:
        yield meter
    finally:
        del model.memory


@contextmanager
def silence(model,condition):
    # Temporary interference only during the picture turn. The question
    # and answer use the untouched released CFB, as does the later cup.
    assert condition in CONDITIONS
    cell=model.cfb.links
    w=cell.w_b.clone()
    b=cell.r_b.clone()
    try:
        if condition=="no_reset":
            cell.r_b.fill_(-1000.)
        elif condition=="no_write":
            cell.w_b.fill_(-1000.)
        elif condition.startswith("spare"):
            cell.w_b[int(condition[-1])]=-1000.
        yield
    finally:
        cell.w_b.copy_(w)
        cell.r_b.copy_(b)


def record(label,test,answers,expected):
    return [dict(arm=label,test=test,part=part,n=r.N,right=sum(a==b for a,b in zip(
        answers[k:k+r.N],expected[k:k+r.N],strict=True)),first=answers[k],output=answers[k:k+r.N])
        for part,k in (("familiar",0),("unfamiliar",r.N))]


def trial(model,early,label):
    with silence(model,label),monitor(model) as meter:
        scene,said=r.turn(model,early,r.PICTURE)
    if label=="no_reset":
        assert not torch.stack(meter.erase).any()
    if label=="no_write":
        assert not torch.stack(meter.write).any()
    if label.startswith("spare"):
        assert not torch.stack(meter.write)[:,:,int(label[-1])].any()
    measured=None
    if label=="base":
        assert len(set(said))==1 and said[0]==EXPECTED
        measured=meter.analyse(early)
    state,ball=r.turn(model,scene,r.CUP)
    n=len(r.NAMES)
    rows=record(label,"ack",said,[EXPECTED]*n)
    rows+=record(label,"cup",ball,["Okay, the ball is under the left cup."]*n)
    for tag,prompt,goal in (("name",r.QUESTION,r.wishes(r.NAMES)),
                ("picture","Draw my picture.",[r.DRAW]*n),
                ("ball","Where is the ball?",["The ball is under the left cup."]*n)):
        _,out=r.turn(model,state,prompt)
        rows+=record(label,tag,out,goal)
    return scene,rows,measured


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    net,d=assembly.load(a.checkpoint,"cpu")
    history=ck.private(a.recall)
    saved=json.loads((history/"recall.json").read_bytes())
    seed=net.core.seed
    assert saved["seed"]==seed and saved["digest"]==fp(a.checkpoint)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    meta=dict(seed=seed,checkpoint=a.checkpoint,digest=fp(a.checkpoint),prior=a.recall,
         source=release.digest((history/"recall.json").read_bytes()),conditions=list(CONDITIONS),
         device="cpu",updates=0,os_input=False,usd=0.,privileged="cut on picture only, direct characters")
    ck.record(folder/"settings.json",dict(**meta,sources=ck.source(),at=now()))
    model=net.core
    release.legacy().cl.FAST["on"]=False
    t=time.perf_counter()
    hello,_=r.turn(model,model.initial(len(r.NAMES)),"Hello.")
    early,_=r.turn(model,hello,r.hear(r.NAMES))
    reference,line=r.turn(model,early,r.PICTURE)
    baseline_w=model.cfb.links.w_b.detach().clone()
    baseline_r=model.cfb.links.r_b.detach().clone()
    for label in CONDITIONS:
        scene,rows,meter=trial(model,early,label)
        if label=="base":
            gap=ck.differences(scene,reference)
            assert gap==0.
            key=dict(ack="picture",cup="cup",name="both",picture="picture_recall",ball="ball")
            for row in rows:
                wanted=[z["answer"] for z in saved["rows"] if z["part"]==row["part"] and z["test"]==key[row["test"]]]
                assert row["output"]==wanted,(row["test"],row["part"])
            assert line==rows[0]["output"]+rows[1]["output"]
            ck.record(folder/"meter.json",dict(gap=gap,matched=len(line),banks=meter))
        assert not ck.differences(model.cfb.links.w_b,baseline_w)
        assert not ck.differences(model.cfb.links.r_b,baseline_r)
        grades={z["test"]:z["right"] for z in rows if z["part"]=="familiar"}
        passed=all(grades[k]>=13 for k in ("name","picture","ball"))
        ck.record(folder/(label+".json"),dict(arm=label,rows=rows,grades=grades,
                  elapsed=time.perf_counter()-t,thresholds=passed))
        print(seed,label,grades,flush=True)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--recall",required=True)
    p.add_argument("--name",required=True)
    run(p.parse_args())
