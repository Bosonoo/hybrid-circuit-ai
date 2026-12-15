"""CA1. Validate the generator, online behaviour and gradients without fitting."""
import sys
from pathlib import Path
import argparse
import time
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from cascade_data import practice, challenge, PANELS, PAIRS, INPUT, HALF, BITS, DECODE
from cascade_model import make, KINDS


def verify(a, test):
    norm = np.linalg.norm(a.x, axis=-1)
    assert np.all((norm == 0) | np.isclose(norm, 1.))
    pulses = (norm[:,0] > 0).nonzero()[0]
    assert (norm.sum(0) == len(pulses)).all() or np.allclose(norm.sum(0), len(pulses))
    assert not a.x[a.end+1:].any()
    words = a.x[pulses[:3], :, :BITS] > 0
    assert (words.sum(2) % 2 == int(test)).all()
    split = a.start != a.end
    q = a.x[a.start:a.end+1, :, :BITS].sum(0)>0
    exact = np.all(words==q[None], axis=2)
    assert (exact.sum(0)==1).all()
    if split:
        assert (np.all(words[:, :, :HALF]==q[None,:,:HALF], axis=2).sum(0)==2).all()
    assert np.array_equal(a.y, a.x[pulses[:3], :, BITS:][exact.argmax(0),
                                                   np.arange(len(q))].argmax(-1))
    if test:
        assert (a.y[::2]!=a.y[1::2]).all()
        assert np.unique(a.y.reshape(-1,2), axis=0, return_counts=True)[1].tolist()==[PAIRS//6]*6
        first = a.x[:, ::2]
        second = a.x[:, 1::2]
        if split:
            assert np.array_equal(first[:a.end],second[:a.end])
            assert np.bincount(exact.argmax(0)).tolist()==[PAIRS*2//3]*3
        else:
            assert np.array_equal(first[pulses[2]:],second[pulses[2]:])
            assert np.bincount(exact.argmax(0)).tolist()==[PAIRS]*2
    else:
        assert len(a.x)==a.end+1+DECODE


def check(device, factory=make):
    torch.set_num_threads(1)
    for seed in (1,2,3):
        for j in range(64):
            verify(practice(seed,j),False)
        for panel in PANELS:
            verify(challenge(seed,panel),True)
    print("Practice and paired cases verified")
    counts = []
    for kind in KINDS:
        net = factory(kind,1).to(device)
        x = torch.from_numpy(practice(1, 7).x).to(device)
        counts.append(sum(p.numel() for p in net.parameters()))
        s = net.zero(x[0])
        size = sum(z[0].numel() for z in s if z is not None)
        with torch.no_grad():
            p = net.physical()
            for a in x:
                s = net.step(s,net.drive(a),p)
                assert all(z.abs().max()<=1. for z in s if z is not None)
            torch.testing.assert_close(net.read(s,p), net(x), rtol=.0002, atol=.00002)
        for j in range(4):
            if j==1:
                start = time.perf_counter()
            net.zero_grad(set_to_none=True)
            net(x).square().sum().backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all()
                       and p.grad.abs().sum()>0 for p in net.parameters())
        print(kind, counts[-1], size, "finite gradients, online, ms",
              round(1000*(time.perf_counter()-start)/3, 1))
    assert counts[0]==counts[1] and abs(counts[0]/counts[2]-1.)<=.02


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--device",default="cpu")
    check(ap.parse_args().device)
