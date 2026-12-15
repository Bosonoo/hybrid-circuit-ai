"""CW1. Verify the one-pulse stream and final-only learning on artificial weights."""
from pathlib import Path
import sys
import hashlib
import numpy as np
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
from word_sequence import (lesson,pool,COLOURS,code,
                           DECODE,BATCH)
from word_voltage import ARMS,make
from cascade_fit import feedhash,digest


def recovered(t):
    # Independent symbolic verification of the training fixtures. The
    # networks never see roles, templates or the recovered story.
    value = (t.x[:-DECODE]>0).astype(np.int64) @ (1<<np.arange(t.x.shape[-1]))
    noun = np.isin(value[:,0],pool()[1])
    colour = np.isin(value[:,0],[code(s) for s in COLOURS])
    ends = np.nonzero(value[:,0]==code("."))[0]
    assert ends[-1]==t.start-1 and np.all(value[-1]==code("?"))
    start = 0
    match = value[noun][-1]
    gold = np.full(BATCH,3)
    cs = [code(c) for c in COLOURS]
    for end in ends:
        n,c = noun.copy(),colour.copy()
        n[:start]=n[end:]=False
        c[:start]=c[end:]=False
        assert n.sum()==c.sum()==1
        n_id = value[n][0]
        c_id = value[c][0]
        assert np.isin(n_id,pool()[1]).all() and np.isin(c_id,cs).all()
        correct = (c_id[:,None]==np.array(cs)).argmax(1)
        gold = np.where(match==n_id,correct,gold)
        start = end+1
    assert np.array_equal(t.y,gold)
    return value


def check():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    for s in range(1,4):
        h = hashlib.blake2b(digest_size=12)
        for i in (0,1,3,898,900,1071,1245,1508,2443,4601,8502,13199):
            t,roles = lesson(s,i,inspect=True)
            actual = recovered(t)
            assert np.array_equal(actual,roles["codes"])
            assert np.array_equal(t.x,lesson(s,i).x)
            assert np.allclose(np.linalg.norm(t.x[:t.end+1],axis=2),1.)
            assert not np.any(t.x[t.end+1:])
            feedhash(h,t)
        print(s,h.hexdigest())
    for d in ("cpu","cuda") if torch.cuda.is_available() else ("cpu",):
        sizes,states,initial = {},{},{}
        for k in ARMS:
            net = make(k,2).to(d)
            sizes[k] = sum(p.numel() for p in net.parameters())
            initial[k] = digest(net.state_dict())
            trial = lesson(2,1605)
            x = torch.from_numpy(trial.x).to(d)
            y = torch.from_numpy(trial.y).to(d)
            out = net(x)
            with torch.no_grad():
                state = net.zero(x[0])
                states[k] = sum(t[0].numel() for t in state if t is not None)
                par = net.physical()
                for e in net.drive(x):
                    state = net.step(state,e,par)
                    for v in state:
                        assert v is None or v.abs().max()<=1.00001
                torch.testing.assert_close(net.read(state,par),out,atol=.0004,rtol=.0004)
            F.cross_entropy(out,y).backward()
            assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        assert states==dict(C=6480,F=80,G=58,P=6480)
        assert initial["C"]==initial["F"]
        assert all(abs(v/sizes["C"]-1)<.02 for v in sizes.values())
        print(d,sizes,states,"parity and finite gradients")


if __name__=="__main__":
    check()
