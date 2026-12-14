"""HZ. Offline decomposition of the actual writes in a definition chain."""
import hashlib
import json
from unittest.mock import patch

import numpy as np
import torch
from associations import advance,Links
from chain_probe import stories,CONFIG,N
from write_probe import locate,reconstruct

SALT = 3806101
B = 2*N
DEPTHS = tuple(range(3,10))
METHODS = ("full","one","Z","F","D","C")


def panel(d,c,seed,h):
    assert h in DEPTHS
    label = str(h)
    # The HX generator still excludes both of the path's endpoints.
    with patch.dict(CONFIG,{label:(h,max(2,h//2))}):
        x,truth,items,want,view = stories(d,c,seed,label,SALT)
    trail,last = locate(x,items,truth)
    assert trail.shape==(B,h) and last.shape==(B,3)
    assert np.all(trail[:,-1]==last[:,0])
    assert all(trail[i,k] not in last[i] for i in range(B) for k in range(h-1))
    assert not (view.xy%2).any() and all(np.array_equal(v[:N],v[N:]) for v in view)
    assert np.bincount(want).tolist()==[B//3]*3 and np.all(want[:N]!=want[N:])
    assert all(len(row)==3*h+2 for row in x)
    for i in range(N):
        path = [[items[j][p] for p in truth[j]] for j in (i,i+N)]
        assert path[0][:2]==path[1][:2] and path[0][-1]!=path[1][-1]
    fingerprint = hashlib.blake2b(digest_size=16)
    fingerprint.update(json.dumps(x).encode())
    for a in (*view,want):
        fingerprint.update(a.tobytes())
    return x,want,view,last,[[items[j][p] for p in truth[j]] for j in (0,N)],fingerprint.hexdigest()


def branch(start,observed,terminal):
    # Labels are restricted to these diagnostic changes. The same writes
    # are applied in their original order without recalculating strengths.
    complete = empty = only = removed = start
    for (key,value,g),has_colour in zip(observed,terminal.unbind(1)):
        use = has_colour[:,None]
        complete = advance(key,value,g,complete)
        empty = advance(key,value*use,g,empty)
        only = advance(key,value*(~use),g,only)
        removed = advance(key,value,g*use,removed)
    assert torch.equal(complete.metric,empty.metric) and torch.equal(complete.metric,only.metric)
    error = float((complete.coupling-(empty.coupling+only.coupling)).abs().max())
    assert error<=.001
    return dict(one=complete,Z=empty,F=Links(empty.metric,-empty.coupling),D=removed,C=only),error


def signed(writes,z,links,last,h):
    signals = [torch.stack(v,1) for v in zip(*writes)]
    product = (z[:,None] @ links.coupling).squeeze(1)
    errors,coefficients = [],[]
    for group in zip(*(x.split(32) for x in (*signals,z,*links,product))):
        k,v,g,a,p,m,read = [x.double() for x in group]
        u,b,w,_ = reconstruct(k,v,g,a)
        predicted = (w[:,None]@v).squeeze(1)
        errors.append(torch.stack([(i-j).abs().amax() for i,j in ((p,u),(m,b),(read,predicted))]))
        coefficients.append(w)
    err = torch.stack(errors).amax(0).tolist()
    assert max(err)<=.001
    table = torch.cat(coefficients).cpu().numpy()
    ends = np.take_along_axis(table,last,axis=1)
    return dict(error=err,terminal=ends.tolist(),**compare(ends,h))


def compare(x,h):
    assert x.shape[1]==3 and np.isfinite(x).all()
    a = x[:,0]
    win = np.abs(a)>np.abs(x[:,1:]).max(1)
    sign = (a if h%2 else -a)>0.
    return dict(median=float(np.median(a)),positive=int((a>0.).sum()),dominant=int(win.sum()),
                expected=int(sign.sum()),both=int((win&sign).sum()),n=len(a))


def synthetic(device):
    # A mixture of u and v goes to zero. v maps to a colour.
    # The first word then reads back the negative colour direction.
    u,v,t = torch.eye(3,dtype=torch.float32,device=device)
    x = (u+v)/np.sqrt(2.)
    def repeat(z):
        return z[None].expand(6,-1)
    strength = torch.ones(6,1,device=device)
    base = Links(torch.eye(3,device=device).expand(6,-1,-1),torch.zeros(6,3,3,device=device))
    data = [(repeat(x),repeat(t*.01),strength),(repeat(v),repeat(t),strength)]
    terminal = torch.tensor([False,True],device=device).expand(6,-1)
    modes,_ = branch(base,data,terminal)
    project = lambda code:(u @ modes[code].coupling @ t).mean().item()
    assert project("Z")<-.8 and project("F")>.8 and project("D")==0.
    assert 0.<project("C")<.1
    a = np.array([[2.,-1.,0.],[-2.,1.,1.],[-.5,1.,-1.],[0.,0.,0.]])
    assert compare(a,4)["both"]==compare(a,5)["both"]==1
    assert compare(a,4)["dominant"]==2 and compare(a,4)["expected"]==2
