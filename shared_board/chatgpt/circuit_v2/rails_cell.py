"""RAILS. Compare two frozen hands under the same pixel-driven finger control."""
import numpy as np
from keyway_cell import Writer
from porthole_cell import advance,bounded
from porthole_light import features

BODIES=("rc","gru","rails","fold")
LEVELS=(8,24)
TOLERANCE=1e-5


def inputs(p,obs,v):
    x=obs @ p["cell.weight_ih"].T+p["cell.bias_ih"]
    h=v @ p["cell.weight_hh"].T+p["cell.bias_hh"]
    r,z,n=np.split(x,3,-1)
    a,b,c=np.split(h,3,-1)
    return bounded(r+a),bounded(z+b),n,c


def electrical(old,retention,candidate):
    """Unit capacitance and time, fixed gate drive during one interval.

    A closed gate holds the old value. Exact zero retention is the infinite
    conductance limit. For interior values use both rails in double precision
    and round back to the original voltage format before the final update.
    """
    z=retention.astype(np.float64)
    n=candidate.astype(np.float64)
    assert (z>=0).all() and (z<=1).all() and (np.abs(n)<=1.).all()
    zero=z==0
    g=-np.log(np.where(zero,1.,z))
    plus=g*(1.+n)/2.
    minus=g*(1.-n)/2.
    total=plus+minus
    target=np.divide(plus-minus,total,where=total!=0,out=n.copy())
    hold=np.exp(-total)
    hold=np.where(zero,0.,hold).astype(old.dtype)
    return hold*old+(1.-hold)*target.astype(old.dtype)


def command(p,v):
    out=v @ p["out.weight"].T+p["out.bias"]
    travel=np.tanh(out[...,:2])
    travel/=np.maximum(1.,np.linalg.norm(travel,axis=-1,keepdims=True))
    return np.concatenate([travel*6.,bounded(out[...,2:])],-1)


def rails(p,x,old):
    reset,hold,n,c=inputs(p,x,old)
    target=np.tanh(n+reset*c)
    v=electrical(old,hold,target)
    return command(p,v),v


def reduced(params,mean):
    """Fold a *constant* per-unit reset into the native update and bias."""
    _,z,n=np.split(params["cell.weight_ih"],3,0)
    _,a,b=np.split(params["cell.weight_hh"],3,0)
    _,u,v=np.split(params["cell.bias_ih"],3,0)
    _,s,t=np.split(params["cell.bias_hh"],3,0)
    assert mean.shape==v.shape and (mean>=0.).all() and (mean<=1.).all()
    w=np.concatenate([np.concatenate([-z,-a],axis=1),
                      np.concatenate([n,b*mean[:,None]],axis=1)],axis=0)
    bias=np.concatenate([-(u+s),v+mean*t])
    return {"cell.weight":w,"cell.bias":bias,
            "out.weight":params["out.weight"],"out.bias":params["out.bias"]}


def size(net):
    return sum(a.size for k,a in net.items() if k.startswith(("cell.","out.")))


class Bridge(Writer):
    def __init__(self,source,method,constant):
        self.w=source.w
        self.kind=method
        self.p=reduced(source.p,constant) if method=="fold" else source.p
        assert source.kind==("rc" if method=="rc" else "gru")
        self.stats=[0.,0.,0]

    def drive(self,st,aim,pos,down):
        x=features(aim-pos,float(down))
        if self.kind=="rails":
            action,v=rails(self.p,x,st.memory)
            # Examiner only. Never replace a voltage by the reference.
            baseline,orig=advance(self.p,"gru",x,st.memory)
            self.stats[0]=max(self.stats[0],float(np.max(abs(v-orig))))
            self.stats[1]=max(self.stats[1],float(np.max(abs(action-baseline))))
            self.stats[2]+=1
        else:
            action,v=advance(self.p,"rc" if self.kind=="fold" else self.kind,x,st.memory)
        return action,st._replace(memory=v,held=down)
