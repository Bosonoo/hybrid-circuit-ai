"""Occlude a moving part of the workspace and compare the three optical inputs."""
import argparse
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch

import assembly
from alias_run import proof
import checkpoint as ck
import dial
import dial_world as world
import glance
import ocular
import outline
from fit_mature import parent_check
from trainer import now


ORIGINS=(23600183,23650421)
SITES=("away","border","interior","random")
NAMES=("fixed","spatial","ocular")


def locations(n,origin):
    g=torch.Generator().manual_seed(origin+173)
    j=torch.arange(n)
    a=(j+torch.randint(4,(1,),generator=g))%4
    side=torch.tensor([[-8,0],[8,0],[0,-8],[0,8]])[a]
    offsets=torch.randint(-7,8,(n,2),generator=g)
    focus_side=torch.where(side==0,offsets,side)
    interior=torch.randint(-4,5,(n,2),generator=g)
    icon=(j//4+torch.randint(4,(1,),generator=g))%4
    random=torch.stack([torch.randint(1,127,(n,),generator=g),
                        91+torch.randint(19,(n,),generator=g)],1)
    def iterate(focus):
        centre=torch.tensor([16+32*focus,100])
        return dict(away=torch.tensor([[32,50]]).expand(n,2),border=centre+focus_side,
                    interior=interior+torch.stack((16+icon*32,100+icon*0),1),random=random)
    return iterate


def expose(strip,position):
    n=len(strip)
    view=strip.new_full((n,3,glance.HEIGHT,128),.5)
    y=dial.ROW-(128-glance.HEIGHT)
    view[:,:,y:y+dial.SIDE]=strip
    covered=ocular.mask(view,position)
    return view*covered+.98*(1.-covered)


def currents(net,strip,xy):
    light=expose(strip,xy)
    y=dial.ROW-(128-glance.HEIGHT)
    fixed=dial.spatial(*dial.contacts(light[:,:,y:y+dial.SIDE],net.filters))
    spatial=glance.spatial(*glance.maps(light,net.filters))
    fitted=ocular.measure(light,net.filters,xy)
    return dial.voltage(torch.stack((fixed,spatial,fitted),1),net.dial)


def history(net,device,index,i,cursor):
    deck=world.make(21810197+20011*index+500608,8,plain=True)
    position=torch.tensor([cursor],device=device,dtype=torch.float)
    strip=world.paint(deck,deck.start)[i:i+1].to(device)
    outputs=currents(net,strip,position)[0].tolist()
    return dict(panel=index,i=i,cursor=cursor,wanted=int(world.ideal(deck)[i]),
                **dict(zip(NAMES,outputs,strict=True)))


def study(net,device,origin,hard,kind):
    n=128
    deck=world.make(origin,n,hard=hard,force=kind)
    position=locations(n,origin)
    entries=[]
    for j in range(4):
        strip=world.paint(deck,torch.full_like(deck.start,j))
        wish=torch.where(deck.aim<0,0,1+(deck.aim==j).long())
        for site,body in position(j).items():
            rows=[]
            for light,xy in zip(strip.split(32),body.split(32),strict=True):
                rows.append(currents(net,light.to(device),xy.to(device)))
            values=torch.cat(rows).cpu()
            entries.append(dict(position=site,focus=j,cursor=proof(body),case=proof(strip),
                   wanted=wish.tolist(),signals=values.tolist()))
    return dict(origin=origin,hard=hard,kind=kind,n=n,entries=entries)


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    reference=parent_check(a.checkpoint,"greet.json")
    net,d=assembly.load(a.checkpoint,"cpu")
    seed=net.core.seed
    assert seed==reference["seed"] and reference["verified"]
    device=a.device
    class Reader:
        filters=net.filters.detach().to(device)
        dial=net.dial.detach().to(device)
    del net,d
    net=Reader()
    meta=dict(seed=seed,model="greet",checkpoint=a.checkpoint,sha256=reference["sha256"],device=device,
            os_input=False,usd=0.,updates=0,origins=ORIGINS,activation=.65,sites=SITES,order=NAMES)
    ck.record(folder/"settings.json",dict(at=now(),**meta,sources=ck.source()))
    t=time.perf_counter()
    old=[history(net,device,1,7,xy) for xy in ([41,104],[41,50])]
    ck.record(folder/"actual.json",dict(original=old[0],clear=old[1]))
    print("case",seed,old[0],flush=True)
    keys=[]
    for origin in ORIGINS:
        for dim in (False,True):
            for j,mode in enumerate(outline.CASES):
                result=study(net,device,origin,dim,j)
                label=f"{origin}_{int(dim)}_{mode}"
                ck.record(folder/(label+".json"),result)
                keys.append(label)
    ck.record(folder/"ocular.json",dict(**meta,seconds=time.perf_counter()-t,panels=keys))
    print(seed,len(keys),round(time.perf_counter()-t,2))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    p.add_argument("--name",required=True)
    run(p.parse_args())
