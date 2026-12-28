"""SAILLOFT. Compare primary link experience and propagation with a common secondary write."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cargo_cell import key,prior,mix,torch,heading
from stowage_run import write as solo
MODES=("current","four","keep","joint","only")


def write(bank,reg,seen,prob,a,hold,repeat=False):
    x=key(seen)
    mass=prob.sum(2,keepdim=True)
    residual=prob@seen[1]-mass*(x@bank)
    b=heading(x,bank,reg,a)
    after=(bank+b.transpose(1,2)@residual).clamp(-1.,1.)
    if repeat:
        after=bank
        value=prob@seen[1]
        for _ in range(4):
            after=(after+.5*(b.transpose(1,2)@(value-(x@after)*mass))).clamp(-1.,1.)
    update=mass*(1.-hold[:,:,None])
    if reg.numel():reg=reg+x.transpose(1,2)@(x*update)
    assert b.isfinite().all()and b.norm(dim=2).amax()<2.00001
    return after,reg


def step(floor,layer,reader,bank,seen,past,reg,mode):
    assert mode in MODES
    orig,log=prior(floor,layer,reader,bank,seen,past,"conflict")
    original,_,_,echo,d,posted=log
    _,(base,cmd),details,post,prime,marks,gain,aux=orig
    read,held,signal=aux[5:]
    prob=details[0]
    mass=prob.sum(-1).clamp(0.,1.)
    a=key(seen)
    sim=(a@a.transpose(1,2)).clamp(0.,1.).square().square()
    pressure=(sim*mass[:,None,:]).amax(2)
    site=1.-(1.-held)*pressure
    if mode=="only":
        protected=prob
        link=posted*0.
        held=torch.zeros_like(held)
    else:
        q=(sim*posted.sum(1).clamp(0.,1.)[:,None,:]).amax(2)
        q=q*(a@bank[:,:,:a.size(-1)]).square().mean(-1).clamp(0.,1.)
        total=posted.sum((1,2))
        q=q*(2.*total/(total+prob.sum((1,2))).clamp_min(1.e-8)).clamp(0.,1.)[:,None]
        protected=prob*(1.-q)[:,:,None]
        link=posted*site[:,:,None]*(1.-q)[:,:,None]
    assert held.min()>=0 and held.max()<=1 and protected.min()>=0 and link.min()>=0
    first,reg1=write(bank,reg,seen,protected,"register",held,mode in ("four","joint","only"))
    primary=first+held[:,:,None]*(bank-first)
    after,r=write(primary,reg1,seen,link,"register",torch.zeros_like(held))
    if mode=="only":
        m,u=solo(floor,(bank,reg),seen,"register")
        assert torch.equal(m,after)and torch.equal(u,r)
    reg=r
    response=mix(base,read,d,signal,echo,"knee")
    state=after,(response,cmd),details,post,prime,marks,gain,aux
    assert reg.isfinite().all()
    audit=dict(norm=(after-bank).square().sum((1,2)).sqrt(),trace=reg.flatten(1).norm(dim=1),
               held=held[:,0],primary=(protected*(1.-held)[:,:,None]).sum((1,2)),
               secondary=link.sum((1,2)))
    return state,reg,audit
