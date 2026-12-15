"""CPa. Run one real stored CP1 model locally. No access to result files."""
from pathlib import Path
import sys
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from chain_switch_test import panel as stories
from pulse_vote_test import panel as votes,CONFIG,HALF,WAIT
from branch_current_test import split,contribution,answer,STEPS,TAG,NAMES,make
from chain_time_test import codes
from cascade_test import endpoint


COLOURS = ("Red","Green","Blue")
FAMILIES = dict(C="Circuit",F="Fixed circuit",G="GRU",P="GRU + links")
PANELS = dict(S="Direct",D="Two links",R="Reversed",T="Balanced",U="Balanced, reversed")
VOTES = ("A","B","C","AB","AC","BC","ABC")


def trace_inputs(x):
    """For display only. Identify the two choices at each time in the input."""
    n = x.shape[1]
    source = x[:12:2].transpose(1,0,2)
    key = codes(x[12,:,:HALF])
    labels = []
    rows = np.arange(n)
    for j in range(3):
        hit = codes(source[:,:,:HALF])==key[:,None]
        assert np.all(hit.sum(1)==1)
        z = hit.argmax(1)
        assert (z[::2]//2==z[1::2]//2).all() and (z[::2]!=z[1::2]).all()
        labels.append(z)
        value = source[rows,z]
        if j<2:
            key = codes(value[:,HALF:2*HALF])
    return np.stack(labels,1),value[:,2*HALF:].argmax(1)


@torch.inference_mode()
def paths(net,t,o,ix):
    # Compute everything on the actual input before decoding the graph for display.
    x = t.x[:21,ix]
    p = net.physical()
    drive = net.drive(torch.from_numpy(x))
    state,parts = split(net,p,drive[:12],3,o=="r")
    v,m = state
    tail = drive[12:]
    ordinary = answer(net,p,state,tail)
    full = answer(net,p,state,tail,[m]*3)
    outputs = []
    for j,part in enumerate(parts):
        wires = [m]*3
        if part is not None:
            wires[j//2] = m-part
        outputs.append(answer(net,p,state,tail,wires))
    power = torch.zeros(len(v),3,2,dtype=torch.float64)
    if m is not None:
        for i,e in enumerate(tail):
            for b in range(2):
                current = contribution(net,v,parts[2*(i//3)+b],p)
                power[:,i//3,b] += current.double().square().sum(1)
            v,_ = net.step((v,m),e,p)
    assert torch.isfinite(power).all()
    positions,goal = trace_inputs(x)
    assert np.array_equal(goal,t.y[ix])
    return dict(ordinary=ordinary.numpy(),clamp=full.numpy(),
                cuts=torch.stack(outputs,1).view(-1,3,2).numpy(),power=power.numpy(),
                positions=positions,goal=goal)


def mix_amplitudes(level):
    assert 0<=level<=120
    r = level/100.
    a = np.array([[1.,0,0],[0,1.,0],[0,0,1.],[1.,1.,0],
                  [r,0,1.],[0,r,1.],[r,r,1.]])
    return a/np.linalg.norm(a,axis=1,keepdims=True)


def mixed_signals(signals,level,ix):
    return np.einsum("ks,snv->knv",mix_amplitudes(level),signals[:3,ix]).astype(np.float32)


@torch.inference_mode()
def mixtures(net,bank,level,ix):
    t,signals,_,values = bank
    p = net.physical()
    x = torch.from_numpy(t.x[:t.start,ix])
    cues = torch.from_numpy(mixed_signals(signals,level,ix))
    state = net.zero(x[0])
    for e in net.drive(x):
        state = net.step(state,e,p)
    scores = []
    for e in net.drive(cues):
        s = net.step(state,e,p)
        blank = torch.zeros_like(e)
        for _ in range(WAIT):
            s = net.step(s,blank,p)
        scores.append(net.read(s,p))
    logits = torch.stack(scores)
    assert torch.isfinite(logits).all()
    return dict(scores=logits.numpy(),colours=values[ix],answer=logits.argmax(2).numpy(),
                heights=mix_amplitudes(level))


class Instrument:
    def __init__(self,name):
        self.name = name
        self.seed = int(name[1])
        self.net,self.meta = endpoint(name,"cpu",TAG,make,STEPS)
        self.history = {o:stories(self.seed,3,o) for o in "fr"}
        self.banks = {k:votes(self.seed,k) for k in CONFIG}

    def select(self,case,o,switches):
        # A case is a fixed set of identifiers. Adjacent trials differ
        # only in the question. Bits 1-3 switch a pair of destinations.
        assert 1<=case<=96 and 0<=switches<8
        j = (case-1)*16+2*switches
        return paths(self.net,self.history[o],o,slice(j,j+2))

    def mix(self,case,k,level):
        assert 1<=case<=192
        return mixtures(self.net,self.banks[k],level,slice(3*(case-1),3*case))
