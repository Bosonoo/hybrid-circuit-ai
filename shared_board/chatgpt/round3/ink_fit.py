"""Precompute demonstration frames on CPU. Hold order fixed within each pair."""
import argparse
import json
from pathlib import Path
import sys
import time

import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from ink_world import SIDE,PATH,TOUCH,STOP,checksum,practice
from ink_hand import Stylus,CODE,TAGS,COUNT,window,evidence,center,prepare
from gesture_train import HOME,OUT,checksum as modelsum,save

BATCH=512
UPDATES=3000


def number(module):
    return sum(p.numel() for p in module.parameters())


def frames(net,world,seed):
    # Examiner demonstrations. A start, normal ticks, release, corrections
    # for a slipped cursor, and quiet trials. No timing channel in the model.
    g=torch.Generator().manual_seed(563141+seed)
    n=len(world.paths)
    idx=torch.arange(n)
    eyes=prepare(world.photo,world.start)
    anchor,strength=center(eyes.blue,net.grid)
    assert torch.equal(anchor.long(),world.paths[:,0])
    f,l=[],[]
    def record(i,at,pos,prior,down,action,empty=False):
        slots,valid=window(pos,net.delta)
        ink=eyes.ink[i[:,None],slots]*valid
        own=(world.mark[i[:,None],slots]<=at[:,None]).float()*valid
        mass=strength[i]
        goal=anchor[i]
        if empty:
            ink,own,mass,goal=[torch.zeros_like(x) for x in (ink,own,mass,goal)]
        f.append(evidence(ink,own,pos,prior,down,goal,mass))
        l.append(action)
    def move(direction):
        out=(direction[:,None].sign()==net.steps[:8]).all(-1)
        assert out.any(-1).all()
        return out.long().argmax(-1)
    t=torch.arange(PATH)[None].expand(n,-1)
    i,j=torch.where(t<world.lengths[:,None]-1)
    peak=world.lengths-1
    pos=world.paths[i,j]
    prior=pos-world.paths[i,(j-1).clamp_min(0)]
    on=torch.ones_like(j,dtype=torch.bool)
    action=move(world.paths[i,j+1]-pos)
    record(i,j,pos,prior,on,action)
    # Off-course while in contact. Its past commands are still the
    # commands it actually sent. Aim for the first missing pixel.
    for _ in range(3):
        shift=net.steps[torch.randint(8,(len(i),),generator=g)]
        shift=shift*torch.randint(1,3,(len(i),1),generator=g)
        after=(pos+shift).clamp(0,SIDE-1)
        diff=world.paths[i,j+1]-after
        use=diff.ne(0).any(-1)
        record(i[use],j[use],after[use],prior[use],on[use],move(diff[use]))
    tip=world.paths[idx,peak]
    last=tip-world.paths[idx,peak-1]
    origin=world.paths[:,0]
    on=torch.ones(n,dtype=torch.bool)
    for _ in range(4):
        record(idx,peak,tip,last,on,torch.full_like(peak,STOP))
        previous=net.steps[torch.randint(9,(n,),generator=g)]
        record(idx,peak*0-1,origin,previous,~on,torch.full_like(peak,TOUCH))
    i=idx.repeat(14)
    pos=torch.randint(SIDE,(len(i),2),generator=g)
    # Include the critical last approach step from each octant.
    pos[:4*n]=origin.repeat(4,1)+net.steps[torch.randint(8,(4*n,),generator=g)]
    prior=net.steps[torch.randint(9,(len(i),),generator=g)]
    diff=origin[i]-pos
    use=diff.ne(0).any(-1)
    record(i[use],i[use]*0-1,pos[use],prior[use],on[i[use]]&False,move(diff[use]))
    record(idx,peak*0-1,world.start,torch.zeros_like(origin),~on,torch.full_like(peak,STOP),True)
    return torch.cat(f),torch.cat(l)


def smoke(dev):
    torch.manual_seed(190031)
    a=practice(1,64)
    size=[]
    for family in "CG":
        net=Stylus(family)
        size.append(number(net))
        x,y=frames(net,a,1)
        assert x.shape==(len(y),COUNT) and x.abs().max()<=1.001 and y.unique().numel()==10
        st=prepare(a.photo,a.start)
        b=net.observe(st)
        assert b[:,49:98].abs().max()==0
        net=net.to(dev)
        loss=F.cross_entropy(net(x[:100].to(dev)),y[:100].to(dev))
        loss.backward()
        assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in net.parameters())
        st=prepare(a.photo.to(dev),a.start.to(dev))
        net.step(st)
    print("checked",size,flush=True)
    assert max(size)<1.01*min(size)


def fit(tag,dev,build=Stylus,code=CODE,course=frames,updates=UPDATES):
    seed=int(tag[-1])
    start=int(time.time())
    torch.manual_seed(215261+seed)
    net=build(tag[0])
    size=number(net)
    initial=modelsum(net)
    w=practice(seed)
    f,l=course(net,w,seed)
    rng=torch.Generator().manual_seed(669391+seed)
    draw=torch.randint(len(f),(updates,BATCH),generator=rng)
    data=checksum(f,l,draw)
    del w
    x,y,table=f.to(dev),l.to(dev),draw.to(dev)
    net=net.to(dev)
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.0001,fused=dev=="cuda")
    losses=[]
    rows=[]
    for step,i in enumerate(table.unbind(0),1):
        opt.zero_grad(set_to_none=True)
        logits=net(x.index_select(0,i))
        expected=y.index_select(0,i)
        ce=F.cross_entropy(logits,expected)
        ce.backward()
        n=torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step()
        hit=(logits.detach().argmax(1)==expected).float().mean()
        losses.append(torch.stack((ce.detach(),n,hit)))
        if step==1 or step%100==0:
            values=torch.stack(losses)
            assert torch.isfinite(values).all()
            cost,norm,accuracy=values.mean(0).tolist()
            rows.append(dict(iteration=step,frames=len(losses)*BATCH,loss=cost,
                             norm=norm,accuracy=accuracy))
            losses=[]
            if step%1000==0:
                print(tag,step,round(accuracy,5),int(time.time())-start,flush=True)
    final=modelsum(net)
    assert final!=initial
    folder=HOME/code
    folder.mkdir(exist_ok=True,parents=True)
    torch.save(net.cpu().state_dict(),folder/(tag+".pt"))
    save(OUT/code/(tag+"_fit.json"),dict(seed=seed,tag=tag,updates=updates,batch=BATCH,
        records=len(f),initial=initial,model=final,practice=data,parameters=size,curve=rows,
        started=start,ended=int(time.time())))


def load(tag,dev,build=Stylus,code=CODE):
    net=build(tag[0])
    net.load_state_dict(torch.load(HOME/code/(tag+".pt"),map_location="cpu",weights_only=True))
    result=json.loads((OUT/code/(tag+"_fit.json")).read_text())
    assert result["model"]==modelsum(net)
    return net.eval().requires_grad_(False).to(dev)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--jobs",nargs="*",choices=TAGS,default=[])
    args=cli.parse_args()
    torch.set_num_threads(1)
    smoke(args.device)
    for name in args.jobs:
        fit(name,args.device)
