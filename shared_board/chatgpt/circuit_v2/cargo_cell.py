"""CARGO. The source and recipient of a correction are distinct numerical currents."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lacquer_cell import key,deposit,prior,mix,torch
from cargo_cases import MODES
from stowage_run import heading


def write(bank,reg,seen,prob,a,hold):
    x=key(seen)
    mass=prob.sum(2,keepdim=True)
    residual=prob@seen[1]-mass*(x@bank)
    b=heading(x,bank,reg,a)
    after=(bank+b.transpose(1,2)@residual).clamp(-1.,1.)
    if a=="advance":assert torch.equal(after,deposit(bank,seen,prob))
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
    if mode in ("normal","pure"):
        protected=prob
        link=posted*site[:,:,None]
    else:
        q=(sim*posted.sum(1).clamp(0.,1.)[:,None,:]).amax(2)
        q=q*(a@bank[:,:,:a.size(-1)]).square().mean(-1).clamp(0.,1.)
        total=posted.sum((1,2))
        q=q*(2.*total/(total+prob.sum((1,2))).clamp_min(1.e-8)).clamp(0.,1.)[:,None]
        protected=prob*(1.-q)[:,:,None]
        link=posted*site[:,:,None]*(1.-q)[:,:,None]
    kind={"normal":"advance","balance":"advance","pure":"register"}.get(mode,mode)
    assert held.min()>=0 and held.max()<=1 and protected.min()>=0 and link.min()>=0
    update,reg=write(bank,reg,seen,protected,kind,held)
    primary=update+held[:,:,None]*(bank-update)
    if mode=="normal":assert torch.equal(primary,original)
    after,reg=write(primary,reg,seen,link,kind,torch.zeros_like(held))
    response=mix(base,read,d,signal,echo,"knee")
    state=after,(response,cmd),details,post,prime,marks,gain,aux
    assert reg.isfinite().all()
    audit=dict(norm=(after-bank).square().sum((1,2)).sqrt(),trace=reg.flatten(1).norm(dim=1),
               held=held[:,0],primary=(protected*(1.-held)[:,:,None]).sum((1,2)),
               secondary=link.sum((1,2)))
    return state,reg,audit
