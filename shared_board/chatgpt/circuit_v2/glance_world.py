"""Procedural chooser to test icon binding. No access to model or predictions."""
from typing import NamedTuple
import numpy as np
import torch
from dial import ROW,SIDE
import dial_world as world


HEIGHT=48
TOP=128-HEIGHT
STYLES={"centred":20611033,"scattered":20621041,"dim":20631049,
        "grey":20641051,"partial":20651053}
N=2048


class Deck(NamedTuple):
    tiles:torch.Tensor
    glow:torch.Tensor
    aim:torch.Tensor
    start:torch.Tensor
    mode:torch.Tensor
    places:torch.Tensor
    grey:torch.Tensor
    partial:torch.Tensor


def make(style,n,origin=None,device="cpu",force=None):
    assert style in STYLES
    if origin is None:
        origin=STYLES[style]
    if style=="partial":
        assert force in (0,None)
        force=0
    data=world.make(origin,n,device,hard=style=="dim",force=force)
    rng=np.random.default_rng(origin+901)
    if style=="centred":
        left=np.tile(7+np.arange(4)*32,(n,1))
        top=np.full_like(left,ROW-TOP)
    else:
        # Ten possible locations for four icons. Tab order is independent
        # of location. The two-cell margins leave all four rims visible.
        cells=np.argsort(rng.random((n,10)),axis=1)[:,:4]
        left=3+(cells%5)*25+rng.integers(-2,3,(n,4))
        top=2+(cells//5)*22+rng.integers(-1,2,(n,4))
    assert left.min()>=0 and (left+19<=128).all() and top.min()>=0 and (top+19<=HEIGHT).all()
    places=torch.as_tensor(np.stack((left,top),2),device=device)
    flag=lambda key:torch.full_like(data.aim,style==key,dtype=torch.bool)
    d=Deck(*data,places,flag("grey"),flag("partial"))
    if style=="partial":
        d=d._replace(aim=torch.full_like(d.aim,-1),mode=torch.full_like(d.mode,5))
    return d


def paint(d,position):
    n=len(position)
    tiles=world.paint(d,position).reshape(n,3,SIDE,4,32).permute(0,1,3,2,4)[:,:,:,:,7:26]
    base=d.tiles[:,:,0,:1,:1][:,None]
    # Render glyphs and borders as grey on the same neutral tile.
    # A real contrast change is retained when chromaticity disappears.
    mark=(tiles.amax(1,keepdim=True)-tiles.amin(1,keepdim=True))>.02
    mono=torch.where(mark,torch.where(base>.5,.04,.96),base)
    tiles=torch.where(d.grey[:,None,None,None,None],mono,tiles)
    # Incomplete focus retains its left and right strokes only.
    r=torch.arange(SIDE,device=position.device)
    upper=((r-9).abs()>=8)[:,None]&((r-9).abs()<8)[None,:]
    tiles=torch.where(d.partial[:,None,None,None,None]&upper,base,tiles)
    x,y=d.places.unbind(-1)
    offsets=(128*y+x)[:,:,None,None]+128*r[:,None]+r[None,:]
    ids=offsets.reshape(n,1,-1).expand(-1,3,-1)
    field=tiles.new_full((n,3,128*HEIGHT),.5)
    return field.scatter(2,ids,tiles.flatten(2)).reshape(n,3,HEIGHT,128)


def centre(d):
    return d.places+9
