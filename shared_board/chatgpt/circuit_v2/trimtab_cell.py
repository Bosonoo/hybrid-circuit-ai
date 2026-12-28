"""TRIMTAB. One local detector and one bounded signal to modulate its write."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from bulkhead_cell import key,torch,prior,mix,write,currents,F
from drydock_cell import recall
from loom_cell import Floor
from viaductr_fit import ADJUST,lock
PRIOR=("current","only","register")
ARMS=("local","depth","weight","both")
MODES=(*PRIOR,*ARMS)


def original(floor):
    # Retain only the five earlier affine write drives, excluding the first
    # row of saline, which belongs to the question and is unchanged.
    tensors={}
    for name in ADJUST:
        start=int(name=="saline")
        module=getattr(floor,name)
        tensors[name]=tuple(q[start:].detach().clone()for q in (module.weight,module.bias))
    assert sum(t.numel()for v in tensors.values()for t in v)==1617
    return tensors


class Modulated:
    # For one message the affine mix is equivalent to using its interpolated
    # weight and bias on every word. Only one local representation, addressing
    # softmax, question, state update and answer path are evaluated.
    activity=Floor.activity

    def __init__(self,layer,terms,g):
        self.layer=layer
        self.terms=terms
        self.g=g[:,:,None]
        assert g.ndim==2 and g.shape[1]==1 and 0<=g.min()and g.max()<=1

    def __getattr__(self,name):
        module=getattr(self.layer,name)
        if name not in ADJUST:return module

        def apply(v):
            w,b=self.terms[name]
            if name=="saline":
                w=torch.cat((module.weight[:1],w))
                b=torch.cat((module.bias[:1],b))
            return torch.lerp(module(v),F.linear(v,w,b),self.g)
        return apply


class System:
    def __init__(self,charge,terms):
        self.key=key
        self.charge=charge
        self.terms=terms

    def step(self,f,layer,reader,bank,seen,past,reg,mode):
        assert mode in ARMS
        g=self.charge(currents(reader,seen)).sigmoid()
        sender=Modulated(f,self.terms,g)if mode in ("weight","both")else f
        r,cov,trace=pulse(sender,layer,reader,bank,seen,past,reg,g,mode in ("depth","both"))
        z=recall.src.cell.inherited.contact(sender,layer,bank,seen,past,"both")[1][0]
        y,_,_=recall.treated(sender,(bank,past,reg),seen,z,r,"register")
        return (r[0],(y,r[1][1]),*r[2:]),cov,trace


def pulse(floor,layer,reader,bank,seen,past,reg,level,depth):
    assert level.shape==(len(bank),1)and level.min()>=0 and level.max()<=1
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
    held,w,permit=held*level,q*level,level
    protected=prob*(1.-w)[:,:,None]
    link=proposed*permit[:,:,None]
    assert held.min()>=0 and held.max()<=1 and protected.min()>=0 and link.min()>=0
    first,reg1=write(bank,reg,seen,protected,"register",held,True)
    if depth:
        direct,verify=write(bank,reg,seen,protected,"register",held,False)
        assert torch.equal(reg1,verify)
        first=torch.lerp(first,direct,level[:,:,None])
    primary=first+held[:,:,None]*(bank-first)
    after,r=write(primary,reg1,seen,link,"register",torch.zeros_like(held))
    reg=r
    response=mix(base,read,d,signal,echo,"knee")
    state=after,(response,cmd),details,post,prime,marks,gain,aux
    assert reg.isfinite().all()
    audit=dict(norm=(after-bank).square().sum((1,2)).sqrt(),trace=reg.flatten(1).norm(dim=1),
               permit=permit[:,0],held=held[:,0],primary=(protected*(1.-held)[:,:,None]).sum((1,2)),
               secondary=link.sum((1,2)))
    return state,reg,audit
