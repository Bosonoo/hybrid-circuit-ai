"""RIGGING. Independent interventions on existing write currents with no new live memory."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sailloft_cell as original
from sailloft_cell import prior,mix,key,torch,write

PRIOR=("current","only","joint")
MODES=(*PRIOR,"guard","post","hold","shield","ratio")


def factors(mode,held,q,prob,posted):
    assert mode in MODES
    s=posted.sum((1,2))[:,None]
    b=prob.sum((1,2))[:,None]
    if mode=="ratio":
        factor=s.square()/(s.square()+b.square()+1.e-6)
        assert factor.isfinite().all()and factor.min()>=0 and factor.max()<=1
        return held*factor,q*factor,factor
    h=held if mode in ("joint","guard","hold")else torch.zeros_like(held)
    w=q if mode in ("joint","guard","shield")else torch.zeros_like(q)
    return h,w,torch.full_like(s,float(mode in ("joint","post")))


def step(floor,layer,reader,bank,seen,past,reg,mode):
    if mode in PRIOR:return original.step(floor,layer,reader,bank,seen,past,reg,mode)
    assert mode in MODES
    orig,log=prior(floor,layer,reader,bank,seen,past,"conflict")
    _,_,_,echo,d,posted=log
    _,(base,cmd),details,post,prime,marks,gain,aux=orig
    read,held,signal=aux[5:]
    prob=details[0]
    mass=prob.sum(-1).clamp(0.,1.)
    a=key(seen)
    sim=(a@a.transpose(1,2)).clamp(0.,1.).square().square()
    pressure=(sim*mass[:,None,:]).amax(2)
    site=1.-(1.-held)*pressure
    q=(sim*posted.sum(1).clamp(0.,1.)[:,None,:]).amax(2)
    q=q*(a@bank[:,:,:a.size(-1)]).square().mean(-1).clamp(0.,1.)
    total=posted.sum((1,2))
    q=q*(2.*total/(total+prob.sum((1,2))).clamp_min(1.e-8)).clamp(0.,1.)[:,None]
    proposed=posted*site[:,:,None]*(1.-q)[:,:,None]
    held,w,permit=factors(mode,held,q,prob,posted)
    protected=prob*(1.-w)[:,:,None]
    link=proposed*permit[:,:,None]
    assert held.min()>=0 and held.max()<=1 and protected.min()>=0 and link.min()>=0
    first,reg1=write(bank,reg,seen,protected,"register",held,True)
    primary=first+held[:,:,None]*(bank-first)
    after,r=write(primary,reg1,seen,link,"register",torch.zeros_like(held))
    reg=r
    response=mix(base,read,d,signal,echo,"knee")
    state=after,(response,cmd),details,post,prime,marks,gain,aux
    assert reg.isfinite().all()
    audit=dict(norm=(after-bank).square().sum((1,2)).sqrt(),trace=reg.flatten(1).norm(dim=1),
               held=held[:,0],primary=(protected*(1.-held)[:,:,None]).sum((1,2)),
               secondary=link.sum((1,2)))
    return state,reg,audit
