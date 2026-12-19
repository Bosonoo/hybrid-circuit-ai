"""Isolated simulated owner header with true view supplied for measurement."""
import argparse
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from itertools import product
import checkpoint as ck
import fibre
from page import header
from trainer import now

ORIGIN=24160927
SCALES=(16,20,24)
MODES=("clear","raw","aligned","offset")


def counts(a):
    return int(a.sum())


def panel(k,bright,dim,origin):
    gen=torch.Generator().manual_seed(origin)
    j=torch.arange(-1,k+1)
    device=torch.cartesian_prod(j,j)
    n=len(device)
    start=torch.randint(56,450,(n,2),generator=gen)
    origin_xy=start+torch.tensor([k,0])
    body=origin_xy+device
    view=torch.cat((start.float(),torch.tensor([k,1.,0.,1.]).expand(n,4)),1)
    grid=torch.arange(32)
    projection=(k*grid+15)//16
    value=origin_xy-start+device
    h=(value[:,:1]-projection).abs()<=1
    v=(value[:,1:2]-projection[:16]).abs()<=1
    mask=v[:,:,None]&h[:,None]
    # Construct in native coordinates, then read a 16 by 32 patch as the
    # registered camera would. A colour title has a separate veto below.
    native=torch.arange(k)//(k//4)
    marker=((native[:,None]+native[None,:])%2).float()
    idx=projection[:16]
    sampled=marker[idx][:,idx]
    assert torch.equal(mask[:,:,16:],fibre.samples(view,body))
    beta=torch.rand((n,1,1,1),generator=gen)*.10+.075
    if not bright:
        beta=1.-beta
    alpha=(.065 if dim else .65)*(1. if bright else -1.)
    base=beta.expand(n,3,16,32).clone()
    base[:,:,:8,:8]+=alpha*(torch.eye(8)+torch.eye(8).flip(0))
    page=base.clone()
    page[:,:,:,16:]+=alpha*sampled
    composited=torch.where(mask[:,None],.98,page)
    covered=torch.where(mask[:,None],.98,base)
    aligned=fibre.repair(composited,view,view,body)
    offset=fibre.repair(composited,view,view,body+torch.tensor([7,0]))
    rejected=view.clone()
    rejected[:,5]=0.
    above=view.clone()
    above[:,1]-=20.*k/16.
    assert torch.equal(aligned[:,:,:,:16],composited[:,:,:,:16])
    assert torch.equal(composited,fibre.repair(composited,view,rejected,body))
    assert torch.equal(composited,fibre.repair(composited,rejected,view,body))
    assert torch.equal(composited,fibre.repair(composited,view,above,body))
    assert torch.equal(covered,fibre.repair(covered,rejected,rejected,body))
    changed=aligned!=composited
    extra=counts(changed&~mask[:,None])
    # A simulated classroom test which gives even a blank marker the
    # measurement position as if it were uniquely valid.
    bare=fibre.repair(covered,view,view,body)
    choices=[header(x) for x in (page,composited,aligned,offset)]
    old=header(covered)
    readings={k:counts(z) for k,z in zip(MODES,choices,strict=True)}
    return dict(k=k,bright=bright,dim=dim,origin=origin,n=n,**readings,
           blind=counts(mask),changed=counts(changed),extra=extra,foreign=counts(changed[:,:,:,:8]),
           max_diff=float((page[:,:,:,16:]-aligned[:,:,:,16:]).abs().max()),
           negative=counts(old),false=counts(header(bare)),new_false=counts(header(bare)&~old),
           lost=counts(choices[1]&~choices[2]))


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    origin=ORIGIN+5011*a.seed
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    meta=dict(seed=a.seed,origin=origin,updates=0,device="cpu",os_input=False,usd=0.,supplied_view=True)
    ck.record(folder/"settings.json",dict(**meta,at=now(),sources=ck.source()))
    start=time.perf_counter()
    rows=[panel(k,b,f,origin) for k,b,f in product(SCALES,(False,True),(False,True))]
    ck.record(folder/"fibre.json",dict(**meta,rows=rows,seconds=time.perf_counter()-start))
    print(a.seed,[sum(r[k] for r in rows) for k in ("n","clear","raw","aligned","offset","lost","new_false","extra")])


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--seed",type=int,choices=(1,2,3),required=True)
    run(p.parse_args())
