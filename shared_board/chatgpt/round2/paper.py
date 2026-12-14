"""World dynamics shared by the local preview and continuous test."""
import torch
from joint import clip_speed,SIDE


class Paper:
    """Rasterize the agent's own ink in the simulator, with no goal or shape input."""
    def __init__(self,pos):
        self.frame = pos.new_full((len(pos),SIDE,SIDE),.5)
        self.line = torch.linspace(0.,1.,13,device=pos.device)[None,:,None]
        self.off = torch.tensor([[0,0],[1,0],[-1,0],[0,1],[0,-1]],device=pos.device)

    def add(self,a,b,down):
        points = a[:,None]+self.line*(b-a)[:,None]
        xy = (points.round().long()[:,:,None,:]+self.off).clamp(0,SIDE-1)
        ix = (xy[...,1]*SIDE+xy[...,0]).flatten(1)
        shade = .5-.45*down.float().unsqueeze(1)
        self.frame.flatten(1).scatter_reduce_(1,ix,shade.expand_as(ix),reduce="amin",include_self=True)


def step(pos,move,v):
    return (pos+(move>0)[:,None]*clip_speed(v)).clamp(0.,127.)
