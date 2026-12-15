"""CAJ. Bound the number of intercell crossings of an incoming difference."""
from pathlib import Path
import sys
import argparse
import hashlib
import numpy as np
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
from rejoin import PANELS,ORDER,WORK,save_json,endpoint,symbols,clock,feedhash,challenge,cases
from cascade_data import PAIRS,DECODE,BITS
from cascade_model import Control,make

REFERENCES = ("blank","other")


def inputs(seed,p):
    assert p in PANELS
    t = (challenge if p=="S" else cases)(seed,p)
    h = hashlib.blake2b(digest_size=12)
    feedhash(h,t)
    idx = np.arange(len(t.y))
    if p=="1":
        idx = idx[idx%3!=1]
    y = t.y[idx]
    x = t.x[:t.end+1+DECODE,idx]
    assert len(y)==2*PAIRS and (y[::2]!=y[1::2]).all()
    alt = np.zeros_like(x[0])
    if p=="S":
        # Use the other of the first two identifiers in this story.
        k = (x[[0,2],:,:BITS]>0).astype(np.float32)
        q = (x[t.start,:,:BITS]>0).astype(np.float32)
        eq = (k==q).all(-1)
        assert (eq.sum(0)==1).all()
        alt[:,:BITS] = (2.*k[eq.argmax(0)^1,np.arange(len(y))]-1.)/np.sqrt(BITS)
        c = x[[0,2],:,BITS:].argmax(-1)
        assert np.array_equal(c[eq.argmax(0),np.arange(len(y))],y)
        assert np.array_equal(c[eq.argmax(0)^1,np.arange(len(y))],y[np.arange(len(y))^1])
    else:
        alt = x[t.start,np.arange(len(y))^1]
        for i in range(len(x)):
            if i!=t.start:
                assert np.array_equal(x[i,::2],x[i,1::2])
    assert np.allclose(np.linalg.norm(alt,axis=1),1.)
    assert (alt!=x[t.start]).any(-1).all()
    return h.hexdigest(),torch.from_numpy(x),symbols(y),t.start,torch.from_numpy(alt)


def rec(net,p,v,sensor,other):
    # Separate the sender on self-links from that on cross-links.
    if isinstance(net,Control):
        r = net.rnn
        i,j,k = F.linear(sensor,r.weight_ih_l0,r.bias_ih_l0).chunk(3,1)
        mat = r.weight_hh_l0
        diag = mat.view(3,net.width,net.width).diagonal(dim1=1,dim2=2)
        correction = (diag*(v-other)[:,None,:]).flatten(1)
        a,b,c = (F.linear(other,mat,r.bias_hh_l0)+correction).chunk(3,1)
        drive = (k+(i+a).sigmoid()*c).tanh()
        return torch.addcmul(drive,(j+b).sigmoid(),v-drive),None
    h,m = v
    keep,gain,div,fixed,variable = p
    a,b = (other*gain).tanh(),(h*gain).tanh()
    if m is None:
        drive = a @ fixed.T + fixed.diagonal()*(b-a)
    else:
        w = fixed+variable*m
        drive = torch.bmm(w,a.unsqueeze(2)).squeeze(2)
        drive = drive+w.diagonal(dim1=1,dim2=2)*(b-a)
    target = div*sensor+drive
    return keep*h+(1.-keep)*target, (4.*(target-h)).tanh() if m is not None else None


def row(net,p,s,sensor,other=None):
    inc,src = (s[0],None) if other is None else other
    v,u = rec(net,p,s[0] if isinstance(net,Control) else s,sensor,inc)
    m = s[1]
    if m is not None:
        send = u if src is None else src
        event = .42*u.unsqueeze(2)*send.unsqueeze(1)
        event.diagonal(dim1=1,dim2=2).copy_(.42*u*u)
        m = .995*(1.-event.abs())*m+event
    return (v,m),(s[0],u)


def limits(net,p,state,cue,r):
    # Every row at t uses voltages from t-1. A presynaptic transient at
    # t updates the recipient's trace, which cannot reach voltage until t+1.
    bound = [state]*len(cue)
    ref = state
    for i,sensor in enumerate(cue):
        ref,source = row(net,p,ref,r if i==0 else sensor)
        next_states = []
        for s in bound:
            new,source = row(net,p,s,sensor,source)
            next_states.append(new)
        bound = next_states
    return [net.read(x,p) for x in [ref]+bound]


@torch.no_grad()
def measure(net,seed,panel,short=False):
    h,x,y,start,alt = inputs(seed,panel)
    p = net.physical()
    answers = {}
    dif = []
    for i in range(0,96 if short else len(y),96):
        batch = x[:,i:i+96]
        pulse = net.drive(batch)
        s = net.zero(batch[0])
        for e in pulse[:start]:
            s = net.step(s,e,p)
        full = s
        cue = pulse[start:]
        for e in cue:
            full = net.step(full,e,p)
        logits = net.read(full,p)
        out = dict(full=logits)
        for ref,r in zip(REFERENCES,(torch.zeros_like(alt[i:i+96]),alt[i:i+96]),strict=True):
            result = limits(net,p,s,cue,net.drive(r))
            out[ref] = result[0]
            for d,val in enumerate(result[1:]):
                out[ref+str(d)] = val
            assert torch.equal(result[-1].argmax(1),logits.argmax(1))
            dif.append(float((result[-1]-logits).abs().amax()))
        for key,z in out.items():
            assert torch.isfinite(z).all()
            answers.setdefault(key,[]).append(z.argmax(1))
    assert max(dif)<=.0001
    a = {k:symbols(torch.cat(v)) for k,v in answers.items()}
    if panel=="1":
        assert a["blank"][::2]==a["blank"][1::2]
        assert a["other"]=="".join(a["full"][i^1] for i in range(len(a["full"])))
    return dict(gold=y,inputs=h,answer=a,error=max(dif))


def inspect(name,tag):
    seed = int(name[1])
    net,m = endpoint(name,"cpu",tag)
    s = {p:measure(net,seed,p) for p in PANELS}
    save_json(WORK/f"CAJ_{tag}_{name}_result.json",dict(meta=m,panels=s))
    print(clock(),tag,name,"response contrasts recorded")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+",choices=ORDER+["check"])
    ap.add_argument("--source",default="CA1",choices=("CA1","CA1R"))
    a = ap.parse_args()
    torch.set_num_threads(1)
    for name in a.names:
        if name=="check":
            for n in ORDER:
                for panel in PANELS:
                    measure(make(n[0],int(n[1])),int(n[1]),panel,True)
            print("Untrained end-to-end and question identities passed.")
        else:
            inspect(name,a.source)
