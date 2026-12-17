"""A closed simulated drawing device. The selected colour is physical UI state."""
from typing import NamedTuple
import torch
import contract as io
import ink_board as paper
from runtime import copy


class Canvas(NamedTuple):
    light: torch.Tensor
    cue: torch.Tensor
    appear: torch.Tensor
    interrupt: torch.Tensor
    paint: torch.Tensor
    mono: torch.Tensor


def pigment(rgb):
    return (rgb[:,0].float()-rgb[:,2].float()).sign().long()


def brush(board,choice,mono=False):
    # Real selection comes from the previous applied mouse edges.
    # Unselected means a neutral pen. No answer or preferred colour here.
    t=choice.float()
    paint=torch.stack((.5+.40*t,.14+0.*t,.5-.40*t),1)
    assert torch.equal(pigment(paint),choice)
    return Canvas(*board,paint,torch.full_like(choice,mono,dtype=torch.bool))


def pixels(board,st):
    background=board.light[:,0].float()/255.
    return torch.where(st.canvas[:,None],board.paint[:,:,None,None],background)


def observe(board,st):
    # Return colour after actual motor events only. The grey diagnostic
    # zeros chromatic contrast but preserves the luminance of every mark.
    image=pixels(board,st)
    y=(image[:,0]+2.*image[:,1]+image[:,2])*.25
    image=torch.where(board.mono[:,None,None,None],y[:,None],image)
    body=st.body
    t=st.t
    idx=torch.arange(len(t),device=t.device)
    stop=st.stopped|(st.held>=board.interrupt)
    image[:,:,:8,:8]=board.cue[idx,stop.long()][:,None]
    x,row=body.cursor.round().long().unbind(1)
    j=torch.arange(9,device=t.device)
    loc=x[:,None]+128*row[:,None]+j%3-1+128*(j//3-1)
    tone=torch.where(body.buttons[:,0]>0,.65,.98)
    image.flatten(2).scatter_(2,loc[:,None].expand(-1,3,-1),tone[:,None,None].expand(-1,3,9))
    zero=t.float()*0.
    return io.Observation(image,body.cursor,body.displacement,body.buttons,body.keys,zero+.02,
                          zero,torch.ones_like(stop)),stop


def tick(net,board,st):
    obs,stop=observe(board,st)
    voltage,live,_=net.tick(obs,st.live)
    raw=io.propose(voltage,st.body)
    cmd=io.veto(raw,~stop)
    prior=st.body
    body=io.apply(prior,cmd)
    other=raw.buttons[:,1:].bool().any(1)|raw.keys.bool().any(1)|(raw.wheel!=0)
    left=cmd.buttons[:,0]>0
    request=raw.buttons[:,0]>0
    start=torch.where((prior.buttons[:,0]>0)[:,None],prior.cursor,body.cursor)
    canvas=paper.draw(st.canvas,start,body.cursor,left)
    new=paper.Live(live,body,canvas,st.t+1,torch.where(left,st.held+1,0),stop)
    row=paper.Record(prior.cursor,body.cursor,prior.displacement.norm(dim=-1),request,left,other,
           stop&(request|other),stop,canvas.flatten(1).sum(1),voltage.pressure[:,0],
           live.retina.centre,live.retina.strength,raw.move,raw.velocity)
    return new,row


class Loop(paper.Loop):
    def step(self):
        after,record=tick(self.net,self.b,self.s)
        copy(self.s,after)
        return record
