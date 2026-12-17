"""R3SAMPLE. Pictures that are indistinguishable before a sharp look.

Tile reversal is an optical distractor. The observer only gets RGB.
Every 4 by 4 block sum is bit-identical before and after reversal.
A visitor gets one of the already registered questions.
"""
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from nearby_world import make_case,AT,N,ordered,axis,gallery as conventional
from find_world import Page,paint,pools,dims,change,draw
from guide_world import reduce

CODE="R3SAMPLE"
SALTS=(801427,228793)
STYLES=("plain","mixed","nearest","extra","soft","alias","crowd")


def grid(n,m,g):
    j=torch.rand(n,16,generator=g).argsort(1)[:,:m]
    return 14+32*torch.stack((j%4,j//4),-1)


def flip(rgb):
    return rgb.reshape(*rgb.shape[:-3],5,4,5,4,3).flip(-2,-4).reshape_as(rgb)


def optics(src,num,g,slots):
    n,k=src.shape[:2]
    # Centre of every 20-square is at its offset 10,10. All replicas
    # use the same gain and same phase, even for the finer samples.
    size=11+torch.randint(5,(n,k),generator=g)*2
    patches=torch.zeros(n,k,20,20,3)
    where=torch.full((n,k,2),10)
    patches=draw(patches.view(-1,20,20,3),src.view(n*k,1,15,15,3),
                 where.view(-1,1,2),size.view(-1,1),"bilinear").view(n,k,20,20,3)
    patches=(patches*1024.).round()/1024.
    reversed_light=flip(patches)
    assert torch.equal(reduce(dims(patches)),reduce(dims(reversed_light)))
    assert (dims(patches)!=dims(reversed_light)).flatten(2).any(2).all()
    intact=torch.arange(slots)<num[:,:,None]
    images=torch.where(intact[...,None,None,None],patches[:,:,None],reversed_light[:,:,None])
    points=grid(n,k*slots,g)
    canvas=torch.zeros(n,128,128,3)
    for i,row in enumerate(points.tolist()):
        for j,(x,y) in enumerate(row):
            canvas[i,y-10:y+10,x-10:x+10]=images[i,j//slots,j%slots]
    return canvas,points.view(n,k,slots,2),size[:,:,None].expand(-1,-1,slots).reshape(n,-1)


def gallery(w,salt,k,turn):
    if k not in ("alias","crowd"):
        return conventional(w,salt,k,turn)
    groups=len(w.targets)//4
    ids=torch.arange(groups*4)//4
    g=torch.Generator().manual_seed(salt+255919)
    order=torch.rand(groups,3,generator=g).argsort(1)
    count=(order+turn)%3
    rgb=w.events.pixels[::4,AT[2]].view(groups,15,3,15,3).transpose(1,2).contiguous()
    slots=3 if k=="alias" else 5
    data,points,scale=optics(rgb,count,g,slots)
    hand=1.+125.*torch.rand(groups,2,generator=g)
    return Page(data[ids],hand[ids],points[:,:,:2][ids].float(),count[ids],scale[ids])


def practice(salt,n,style):
    assert n%3==0 and style in range(4)
    g=torch.Generator().manual_seed(salt)
    shapes,_=pools("cpu",False)
    a=torch.randint(len(shapes),(n,),generator=g)
    b=(a+torch.randint(1,len(shapes),(n,),generator=g))%len(shapes)
    codes=shapes[torch.stack((a,b),1)]
    sample=paint(codes[:,0],g)
    count=torch.randperm(n,generator=g)%3
    start=2.+124.*torch.rand(n,2,generator=g)
    if style in (2,3):
        m=style
        both=torch.stack((count,torch.full_like(count,2)),1)
        assert not codes[:,0].eq(codes[:,1]).all(1).any()
        board,places,_=optics(paint(codes,g),both,g,m)
        return sample,board,start,places[:,0,:2].float(),count
    pos=grid(n,6,g)+torch.randint(-3,4,(n,6,2),generator=g)
    y=shapes[torch.randint(len(shapes),(n,6),generator=g)]
    candidates=torch.randint(12,(n,2),generator=g)
    for i,target in enumerate(codes[:,0].tolist()):
        used={tuple(target)}
        for j in range(6):
            if j<count[i]:
                y[i,j]=codes[i,0]
            elif j<2 or tuple(y[i,j].tolist()) in used:
                rival=change(target,int(candidates[i,j%2]),used)
                used.add(rival)
                y[i,j]=torch.tensor(rival)
    assert y.eq(codes[:,0:1]).all(2).sum(1).eq(count).all()
    size=11+2*torch.randint(5,(n,6),generator=g)
    board=draw(torch.full((n,128,128,3),.25),paint(y,g),pos,size,"bilinear" if style==0 else "nearest")
    return sample,board,start,pos[:,:2].float(),count
