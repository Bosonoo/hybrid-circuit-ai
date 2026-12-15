"""OX. Counterfactual page writes on held plans, scored by physical contact."""
from pathlib import Path
import argparse
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import sys
from unittest.mock import patch

import numpy as np
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,load_json,save_json
from project import Spoken
from train import clock,setup
from spatial_book import ink,teacher
from spatial_model import LayoutStream,load
from position_panels import sample
from spatial_test import play,Paper,QUIET
from spatial_mark import LENGTH,METER,assess
from assemble import digest

SALT = 534793
NAMES = tuple(a+s for s in "123" for a in "CG")
MODES = ("initial","revised","P","F","E","B","O","Z")
GROUPS = ("H","WH")


def bits(v):
    return "".join("1" if p else "0" for p in v)


def individual(actual,cases,later):
    """Independent counts by role. Find contact intervals by changes of state."""
    n = len(cases)
    i,j,r = np.asarray([[t[k] for k in ("i","j","r")] for t in cases]).T
    flip = np.roll(i,n//2)!=i
    assert (flip==(np.roll(j,n//2)==j)).all()
    assert flip.sum()==n//2
    ref = ink(i,j,r,METER)
    ok = np.zeros((n,2),bool)
    two = np.zeros(n,bool)
    for q,trial in enumerate(actual):
        pressed = np.flatnonzero(trial[:,3]>0)
        if not len(pressed):
            continue
        sections = np.split(pressed,np.flatnonzero(pressed[1:]-pressed[:-1]>1)+1)
        two[q] = len(sections)==2
        for k,indices in enumerate(sections[:2]):
            got,goal = trial[indices,:2],ref[q,k]
            if indices[-1]>=LENGTH-1 or np.sum((got[0]-goal[0])**2)>4 or np.sum((got[-1]-goal[-1])**2)>9:
                continue
            dx = got[:,0,None]-goal[:,0]
            dy = got[:,1,None]-goal[:,1]
            near = dx*dx+dy*dy<=9.
            ok[q,k] = (near.any(0).sum()*10>=9*METER and near.any(1).sum()*10>=9*len(got))
    corrected = np.where(flip,ok[:,0],ok[:,1])
    kept = np.where(flip,ok[:,1],ok[:,0])
    return dict(corrected=corrected,kept=kept,two=two,pending=later,whole=two&corrected&kept&~later)


def mark(actual,cases,later):
    summary = assess(actual,cases,later)
    flags = individual(actual,cases,later)
    whole = flags["whole"]
    n = len(whole)//2
    assert summary["whole"]==whole.sum()
    assert summary["pairs"]==(whole[:n]&whole[n:]).sum()
    assert summary["made"]==flags["corrected"].sum()+flags["kept"].sum()
    assert summary["exact_count"]==flags["two"].sum() and summary["pending"]==later.sum()
    return dict(flags={k:bits(v) for k,v in flags.items()},
                meter={k:summary[k] for k in ("n","whole","pairs","made","starts","exact_count","pending")})


class Reread:
    """Allow only interventions on page updates. Log unaltered voltages."""
    def __init__(self,f,mode,sign=None):
        self.f,self.mode,self.sign = f,mode,sign
        self.volts = []
        self.changed = []

    def __call__(self,s,old,page,ink,hard):
        assert hard
        j = len(self.volts)
        out = self.f(s,old,page,ink,hard)
        self.volts.append(out.choice[:,0].clone())
        mode = self.mode
        if j==3 or mode in ("initial","revised") or (mode=="E" and j!=2) or (mode=="B" and j==2):
            self.changed.append(torch.zeros_like(out.choice[:,0],dtype=torch.bool))
            return out
        assert j<3
        if mode=="Z":
            changed = page
        else:
            if mode=="P":
                weight = (2.*out.choice).sigmoid()
            elif mode=="O":
                weight = self.sign[j,:,None].float()
            else:
                assert mode in ("F","E","B")
                weight = torch.ones_like(out.choice)
            keep = torch.lerp(old,page,weight[:,:,None])
            changed = torch.lerp(keep,s.what[:,None],(weight*s.update)[:,:,None])
            if mode=="P":
                assert torch.equal(changed,self.f(s,old,page,ink,False).page)
            else:
                equal = (weight==(out.choice>0))[:,0]
                assert torch.equal(changed[equal],out.page[equal])
        assert torch.isfinite(changed).all()
        self.changed.append((changed!=out.page).flatten(1).any(1))
        return out._replace(page=changed)


def roll(agent,cases):
    n = len(cases)
    pos = torch.tensor([x["start"] for x in cases],device=agent.device,dtype=torch.float32)
    paper = Paper(pos)
    st = agent.net.start(n)
    early = torch.zeros(n,device=pos.device,dtype=torch.bool)
    for k,q in enumerate(zip(*(row["lines"] for row in cases),strict=True)):
        st,pos,reply,finish,trace = play(agent,st,pos,paper,q,QUIET if k<3 else LENGTH)
        if k<3:
            early |= (trace[:,:,3]>0).any(1)
    assert k==3
    later = (st.program[:,LENGTH:,4]>0).any(1)
    return trace.cpu().numpy(),later.cpu().numpy(),early.cpu().numpy(),reply,finish


def replay(agent,mode,cases,old=None):
    unit = agent.net.layout
    recorder = Reread(unit.combine,mode,old)
    with patch.object(unit,"combine",recorder):
        observed = roll(agent,cases)
    if mode in ("initial","revised"):
        ordinary = roll(agent,cases)
        assert all(np.array_equal(a,b) for a,b in zip(observed,ordinary,strict=True))
    path,later,early,reply,end = observed
    meta = mark(path,cases,later)
    go = torch.stack(recorder.volts)
    changes = torch.stack(recorder.changed)
    assert torch.isfinite(go).all() and go.shape==changes.shape==(4,len(cases))
    assert not changes[-1].any()
    choose = go>0
    meta.update(early=bits(early),ack=bits((reply=="Okay.")&end),
                signs=list(map(bits,choose.tolist())),different=list(map(bits,changes.tolist())))
    return meta,choose[:3].clone()


@torch.inference_mode()
def experiment(name,d,p,device):
    assert name in NAMES
    c = Spoken(d)
    doc = dict(name=name,started=clock(),salt=SALT,meta={})
    groups = {}
    for label in GROUPS:
        cases,h = sample(d,p,int(name[1]),label,SALT)
        assert h!=sample(d,p,int(name[1]),label)[1]
        doc[label] = dict(inputs=h,examples=[cases[0],cases[len(cases)//2]])
        groups[label] = cases
    sign = {}
    for tag in ("O1","O1R"):
        net,m = load(name,c,device,tag)
        assert digest(net.state_dict())==m["model_hash"]
        doc["meta"][tag] = m
        agent = LayoutStream(net,c)
        for label,cases in groups.items():
            row = doc[label]
            for mode in (MODES[:1] if tag=="O1" else MODES[1:]):
                row[mode],v = replay(agent,mode,cases,sign.get(label) if mode=="O" else None)
                if tag=="O1":
                    sign[label] = v
                elif mode!="revised":
                    # Page contents have no path back to the feedforward choice.
                    assert row[mode]["signs"]==row["revised"]["signs"]
                print(clock(),name,label,mode,"done",flush=True)
        assert digest(net.state_dict())==m["model_hash"]
        del net,agent
    doc["ended"] = clock()
    save_json(WORK/f"OX_{name}_result.json",doc)

def fixture(d,p,device):
    """No model files or test prompts sent to a fitted agent."""
    from layout import Signals
    from project import K
    for label in GROUPS:
        for seed in (1,2,3):
            cases,h = sample(d,p,seed,label,SALT)
            assert h!=sample(d,p,seed,label)[1]
            i,j,r = np.asarray([[t[k] for k in ("i","j","r")] for t in cases]).T
            m = len(cases)
            x,s = teacher(i,j,r)
            trial = np.zeros((m,LENGTH,4),np.float32)
            trial[:,:x.shape[1]*x.shape[2]] = np.concatenate((x*48.+64.,s),-1).reshape(m,-1,4)
            trial[0,40:50,3] = 0.
            trial[1,36,:2] += 5.
            trial[2,151:232,:2] += 30.
            trial[3,:,3] = 0.
            trial[4,287:299,3] = 1.
            later = np.arange(m)==5
            res = mark(trial,cases,later)
            assert res["flags"]["whole"]=="000000"+"1"*(m-6)
    from layout import Layout
    from types import SimpleNamespace
    torch.manual_seed(251)
    r = lambda *shape:torch.randn(*shape,device=device)
    for a in "CG":
        n,h = 16,112
        unit = Layout(a,h).to(device)
        ink = SimpleNamespace(say=lambda x:x)
        sig = [Signals(r(n,2,h),r(n,2),r(n,K).softmax(1),r(n,h),r(n,2,K).softmax(2),
                       r(n,2,1).sigmoid(),r(n,2,1,2),r(n,2,116,2),r(n,h)) for _ in range(4)]
        prior,prev = r(n,K,h),r(n,K,h)
        recorded = r(3,n)>0
        for mode in MODES:
            f = Reread(unit.combine,mode,recorded)
            for j,s in enumerate(sig):
                z = f(s,prior,prev,ink,True)
                y = unit.combine(s,prior,prev,ink,True)
                assert all(torch.equal(z[k],y[k]) for k in (0,1,2,3,5))
                if j==3 or mode in ("initial","revised") or (mode=="E" and j!=2) or (mode=="B" and j==2):
                    expected = y.page
                elif mode=="P":
                    expected = unit.combine(s,prior,prev,ink,False).page
                elif mode=="Z":
                    expected = prev
                else:
                    sign = recorded[j] if mode=="O" else torch.ones(n,dtype=torch.bool,device=device)
                    gate = s.gate.clone()
                    gate[:,0] = sign.float()*2-1
                    expected = unit.combine(s._replace(gate=gate),prior,prev,ink,True).page
                assert torch.equal(z.page,expected)
    print("Artificial histories, contact errors and all eight page comparisons checked",device)


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--device",default="cuda")
    a = ap.parse_args()
    setup(a.device)
    torch.use_deterministic_algorithms(True)
    d,p = (load_json(WORK/f"{k}.json") for k in ("practice","panels"))
    if a.names==["check"]:
        with torch.inference_mode():
            fixture(d,p,a.device)
    else:
        for name in a.names:
            experiment(name,d,p,a.device)
