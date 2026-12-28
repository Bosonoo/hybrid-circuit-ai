"""LAMINATE. The same numerical write rule applies at every owner contact."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pavilion_cell import key,deposit,mix,prior,torch
from laminate_cases import MODES


def step(floor,layer,reader,bank,seen,past,mode):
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
    active=posted.sum(2 if mode in ("source","reverse")else 1).clamp(0.,1.)
    q=(sim*active[:,None,:]).amax(2)
    familiar=(a@bank[:,:,:a.size(-1)]).square().mean(-1).clamp(0.,1.)
    if mode=="global":q=active.amax(1,True).expand_as(q)
    if mode in ("joint","reverse","spare"):q=q*familiar
    if mode=="normal":q=q*0.
    protected=prob*(1.-q)[:,:,None]
    next0=deposit(bank,seen,protected)
    primary=next0+held[:,:,None]*(bank-next0)
    link=posted*site[:,:,None]
    if mode in ("joint","reverse"):link=link*(1.-q)[:,:,None]
    after=deposit(primary,seen,link)
    if mode=="normal":assert torch.equal(original,primary)
    response=mix(base,read,d,signal,echo,"knee")
    state=after,(response,cmd),details,post,prime,marks,gain,aux
    # Audit after transition. These signals do not become inputs on another step.
    def amount(v):return v.sum((1,2))
    audit=dict(primary=amount(prob),retained=amount(protected),first=amount((bank-primary).abs()),
               proposed=amount(posted),secondary=amount(link),second=amount((after-primary).abs()),
               inhibit=q.amax(1),hold=held[:,0],familiar=familiar.amax(1))
    return state,audit
