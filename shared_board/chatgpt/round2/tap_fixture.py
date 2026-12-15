"""K2. No learning. Check locality, soft read, state continuity and preserved outputs."""
from pathlib import Path
import argparse
import sys
import os
os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tap_model import Writing,Stream,Circuit,MouseStream,W,L,BANKS,KEYS,SHARED
from project import Spoken
from lessons import WORK,load_json
from train import setup


def gradients(net,device):
    bundle = net.taps
    n,t = 8,7
    def v(*shape):
        return torch.randn(*shape,device=device)
    words = v(n,t,net.ink.units.width)
    active = torch.ones(n,t,device=device,dtype=torch.bool)
    state = v(n,bundle.h).tanh()
    memory = .18*v(n,BANKS,KEYS,W*L+65)
    glyph,drive = bundle.project(words,active,state,memory)
    event = (v(n,10,1)>0).float()
    probabilities,charge = bundle.run(glyph,drive,net.start(n).tap_voltage,event)
    assert probabilities.shape==(n,10,L)
    torch.testing.assert_close(probabilities.sum(-1),torch.ones(n,10,device=device))
    assert probabilities.min()>=0 and torch.isfinite(charge).all()
    score = torch.log(probabilities[...,2]+.0000001).mean()
    score.backward()
    assert all(p.requires_grad==k.startswith("taps.") for k,p in net.named_parameters())
    for k,p in net.named_parameters():
        if p.requires_grad:
            assert torch.isfinite(p.grad).all() and p.grad.abs().amax()>0,k
        else:
            assert p.grad is None
    with torch.inference_mode():
        voltage = net.start(n).tap_voltage.clone()
        p,q = bundle.run(glyph,drive,voltage,event)
        r,s = bundle.run(glyph,drive,voltage,event[:,:6])
        u,j = bundle.run(glyph,drive,s,event[:,6:])
        torch.testing.assert_close(q,j)
        torch.testing.assert_close(p,torch.cat((r,u),1))
        # A single neighbouring influence can travel one place per tick.
        stim = voltage.clone()
        stim[:,5] = 1.
        for cut in (False,True):
            p,q = bundle.run(glyph,drive,voltage,event[:,:1],disconnect=cut)
            r,s = bundle.run(glyph,drive,stim,event[:,:1],disconnect=cut)
            changed = (q!=s).any(2).any(0).nonzero()[:,0].tolist()
            assert changed==([5] if cut else [4,5,6])
        # Reversal alone is not wired in. No wrap across the word boundaries.
        stim = voltage.clone()
        stim[:,0] = 1.
        _,q = bundle.run(glyph,drive,stim,event[:,:1])
        _,r = bundle.run(glyph,drive,voltage,event[:,:1])
        assert (q!=r).any(2).any(0).nonzero()[:,0].tolist()==[0,1]
        # Equal local conditions force equal simultaneous updates inside.
        same = torch.zeros_like(drive)
        same_glyph = glyph[:,:1].expand(-1,W,-1)
        _,q = bundle.run(same_glyph,same,voltage,event[:,:1])
        torch.testing.assert_close(q[:,1:-1],q[:,1:2].expand(-1,W-2,-1),atol=0,rtol=0)


@torch.inference_mode()
def parity(net,c,device):
    ordinary = Circuit(net.arm,c,1)
    ordinary.load_state_dict({k:v for k,v in net.state_dict().items() if not k.startswith("taps.")})
    earlier,later = MouseStream(ordinary.to(device).eval(),c),Stream(net.eval(),c)
    n = 4
    a,b = earlier.net.start(n),later.net.start(n)
    def equal(one,two):
        assert all(torch.equal(x,y) for x,y in zip(one,two,strict=True))
    equal(a,b.body)
    pos = torch.full((n,2),48.,device=device)
    for j in range(3):
        words = ["blue", "home", "paper", "morning"][j:j+1]*n
        rgb = None if j==0 else torch.rand(n,128*128,3,device=device)
        t,e = earlier.observe(words,a,frame=rgb)
        u,g = later.observe(words,b,frame=rgb)
        assert torch.equal(b.tap_voltage,u.state.tap_voltage)
        assert torch.equal(t.context,u.context) and torch.equal(t.spelling,u.spelling)
        equal(e,g)
        a,b = t.state,u.state
        equal(a,b.body)
        pulses = b.pulse.new_zeros(n,9,1,dtype=torch.float32)
        pulses[:,0] = 1.
        start = b
        events = []
        for _ in range(9):
            m,v,d,a = ordinary.event(a,pos,e,earlier.motor_fixed,earlier.visual)
            x,y,z,b,q = net.event(b,pos,g,later.motor_fixed,later.visual)
            equal((m,v,d),(x,y,z))
            equal(a,b.body)
            events.append(q)
        seq,final = net.taps.run(start.glyph,start.tap_drive,start.tap_voltage,pulses)
        torch.testing.assert_close(seq,torch.stack(events,1))
        torch.testing.assert_close(final,b.tap_voltage)
        assert not torch.equal(start.tap_voltage,final)


def check(device):
    setup(device)
    torch.use_deterministic_algorithms(True)
    c = Spoken(load_json(WORK/"practice.json"))
    shapes = []
    for a in "CG":
        net = Writing(a,c,1).to(device)
        gradients(net,device)
        parity(net,c,device)
        total = sum(p.numel() for p in net.parameters())
        active = sum(p.numel() for p in net.parameters() if p.requires_grad)
        state = sum(v.numel() for v in net.start(1))
        shapes.append((total,active))
        print(a,device,total,active,state,"locality, sharing, gradients and old outputs checked")
    assert all(abs(x/y-1)<.01 for x,y in zip(*shapes))


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device",default="cpu")
    check(ap.parse_args().device)
