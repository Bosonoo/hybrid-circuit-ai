"""ESTUARY. Return from slow to fast activity in the existing neural hand.

The first 32 numbers drive choices. Four temporal levels have no new
trained coefficients. This is a continuous, bounded adaptation of the
update in Benna & Fusi (2016), Methods equations 10 and 11.
"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch
from signpostr_world import Contrast
from signpost_cell import State,SIZE

METHODS=("base","chain","oneway","parallel","modes")
TAKE=(0,1,4,8,16,32,64,128,256)


def transform():
    mat=np.eye(4)
    for k in range(4):
        # Left neighbour at the fast end is the input.
        r=4.**(-k-1)
        if k>0:
            mat[k,k-1]=r
            mat[k,k]-=r
        if k<3:mat[k,k+1]=r/2
        mat[k,k]-=r/2
    cap=2.**np.arange(4)
    # Capacitances turn this into a real symmetric matrix.
    gram=np.sqrt(cap[:,None]/cap)*mat
    assert np.allclose(gram,gram.T,atol=1e-15)
    modes,v=np.linalg.eigh(gram)
    coeff=v[0]**2
    assert np.all((modes>0)&(modes<1))and abs(coeff.sum()-1)<1.e-13
    return mat,cap,modes,coeff


A,C,L,W=transform()
LEAK=1-1/(8*4.**np.arange(4))
MIX=np.array([8,4,2,1])/15.


def impulse():
    u=np.array([1.,0.,0.,0.])
    v=np.ones(4)
    out=[]
    for t in range(257):
        p=float(u[0])
        exact=float(W @ v)
        assert abs(p-exact)<2.e-13
        if t in TAKE:
            out.append(dict(events=t,fast=p,slow=float(u[3]),total=float(C @ u),
                            parallel=float(MIX @ LEAK**t),oneway=float(.875**t),
                            modes=exact,error=abs(p-exact)))
        y=A @ u
        assert y.min()>=0 and y.max()<=u.max()+1.e-14
        assert abs(C @ (u-y)-C[-1]*u[-1]/512)<1.e-14
        v=L*v
        u=y
    return out


def altered(levels,kind,method):
    if kind=="sham":return levels.clone()
    assert method=="chain"and kind in ("slow_zero","slow_swap","full_swap")
    other=levels[torch.arange(len(levels))^1]
    if kind=="full_swap":return other
    return torch.cat((levels[:,:1],(other[:,1:]if kind=="slow_swap"else
                                  torch.zeros_like(levels[:,1:]))),1)


class Levels(Contrast):
    def __init__(self,net,method):
        super().__init__(net.kind)
        assert method in METHODS
        self.load_state_dict(net.state_dict())
        self.requires_grad_(False).eval()
        self.method=method
        self.parallel=method in ("parallel","modes")
        self.levels=1 if method=="base"else 4
        self.ret=torch.tensor(LEAK if method=="parallel"else L,dtype=torch.float32)[None,:,None]
        self.mix=torch.tensor(MIX if method=="parallel"else W,dtype=torch.float32)[None,:,None]
        self.a=torch.tensor(A,dtype=torch.float32)
        if method=="oneway":self.a[0,1]=0
        # Observation only. No counters enter the transition.
        self.clipped=0
        self.components=0

    def initial(self,n):
        s=super().initial(n)
        return State(s.memory.new_zeros(n,self.levels,SIZE),s.eligibility,s.held)

    def seen(self,m):
        assert m.ndim==3 and m.shape[1:]==(self.levels,SIZE)
        return (m*self.mix).sum(1)if self.parallel else m[:,0]

    def tick(self,hand,image,state):
        # Reuse the unchanged visual and movement transition. Replace only
        # the update on a frame showing an actual outcome. At that tick
        # the rendered task has no buttons, so no action is possible.
        from signpost_cell import see
        m=state.memory
        now=state._replace(memory=self.seen(m))
        # The eligibility trace and hand see exactly the original pixels.
        # No second evaluation of the gates on a mark.
        current,after,raw,scores=super().tick(hand,image,now)
        if after.memory is not now.memory:
            sig=see(image)[5]
            active=sig.amax(1)>0.
            assert active.any() and not current.any()
            if self.method=="base":m=after.memory[:,None]
            else:
                # Only one update when a mark was seen. The gated learned
                # result is already carried in after.memory.
                delta=after.memory-now.memory
                if self.parallel:unbound=self.ret*m+delta[:,None]
                else:
                    unbound=self.a @ m
                    unbound[:,0]+=delta
                self.clipped+=int((unbound[active].abs()>1).sum())
                self.components+=int(active.sum())*self.levels*SIZE
                m=torch.where(active[:,None,None],unbound.clamp(-1,1),m)
        return current,after._replace(memory=m),raw,scores
