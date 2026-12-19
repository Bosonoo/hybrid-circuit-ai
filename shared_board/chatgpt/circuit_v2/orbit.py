"""Controlled focus experiment. Only the simulated key adapter receives these voltages."""
import argparse
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch

import assembly
from alias_run import proof
import checkpoint as ck
import dial
from fit_mature import parent_check
import glance
import glance_probe as ref
import glance_world as w
import ocular
from trainer import now


SITES=("away","border","interior","random")
ARMS=("fixed","spatial","ocular","offset")
STYLES=("scattered","grey","dim","partial")


def deck(style):
    i=STYLES.index(style)
    elements=[]
    for mode in ([0] if style=="partial" else range(5)):
        origin=23880401+1009*i+41*mode
        elements.append(w.make(style,256 if mode==0 else 64,origin,force=mode))
    return w.Deck(*(torch.cat(fields) for fields in zip(*elements,strict=True)))


def positions(style,group):
    n=len(group.start)
    g=torch.Generator().manual_seed(23880401+1009*STYLES.index(style)+7199)
    def draw(a,b,*shape):
        return torch.randint(a,b,shape,generator=g)
    centres=w.centre(group)+torch.tensor([0,w.TOP])
    j=torch.arange(n)
    rim=centres[j,group.start]
    offset=torch.tensor([[-8,0],[8,0],[0,-8],[0,8]])[j%4]
    edge=torch.where(offset==0,draw(-7,8,n,2),offset)
    icon=centres[j,draw(0,4,n)]
    return dict(away=torch.tensor([[62,50]]).repeat(n,1),border=rim+edge,
                interior=icon+draw(-4,5,n,2),random=torch.stack((draw(1,127,n),draw(w.TOP,127,n)),1))


def responses(group,cursor,kernel,device):
    rows={key:[] for key in ARMS}
    n=len(cursor)
    y=dial.ROW-w.TOP
    for j in range(4):
        image=w.paint(group,torch.full_like(group.start,j))
        signals={key:[] for key in ARMS}
        for start in range(0,n,32):
            xy=cursor[start:start+32].to(device)
            x=image[start:start+32].to(device)
            mask=ocular.mask(x,xy)
            light=mask*x+(1.-mask)*.98
            signals["fixed"].append(dial.spatial(*dial.contacts(light[:,:,y:y+dial.SIDE],kernel)))
            signals["spatial"].append(glance.spatial(*glance.maps(light,kernel)))
            signals["ocular"].append(ocular.measure(light,kernel,xy))
            wrong=torch.stack((xy[:,0]+7,xy[:,1]),1)
            signals["offset"].append(ocular.measure(light,kernel,wrong))
        for key in ARMS:
            rows[key].append(torch.cat(signals[key]).cpu())
    return {key:torch.stack(rows[key],1) for key in ARMS}


@torch.no_grad()
def run(a):
    torch.set_num_threads(1)
    stage=parent_check(a.checkpoint,"greet.json")
    net,_=assembly.load(a.checkpoint,"cpu")
    seed=net.core.seed
    assert seed==stage["seed"] and stage["verified"]
    kernel=net.filters.detach().to(a.device)
    weight=net.dial.detach().cpu()
    del net
    folder=ck.private(a.name)
    folder.mkdir(exist_ok=False)
    meta=dict(seed=seed,checkpoint=a.checkpoint,sha256=stage["sha256"],origins=23880401,os_input=False,
              updates=0,usd=0.,styles=STYLES,arms=ARMS,sites=SITES,ticks=ref.ui.LIMIT,device=a.device)
    ck.record(folder/"settings.json",dict(**meta,at=now(),sources=ck.source()))
    begin=time.perf_counter()
    for style in STYLES:
        group=deck(style)
        description={k:getattr(group,k).tolist() for k in ("aim","mode","start")}
        description["frames"]=[proof(w.paint(group,torch.full_like(group.start,j))) for j in range(4)]
        for key,x in positions(style,group).items():
            codes=responses(group,x,kernel,a.device)
            scores=[]
            for name in ARMS:
                for drop in (False,True):
                    score=ref.score(group,codes[name],weight,drop)
                    scores.append(dict(arm=name,drop=drop,**score))
            ck.record(folder/(style+"_"+key+".json"),dict(deck=description,hand=proof(x),scores=scores))
        print(style,round(time.perf_counter()-begin,2),flush=True)
    ck.record(folder/"orbit.json",dict(**meta,seconds=time.perf_counter()-begin))


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--name",required=True)
    p.add_argument("--checkpoint",required=True)
    p.add_argument("--device",choices=("cpu","cuda"),default="cuda")
    run(p.parse_args())
