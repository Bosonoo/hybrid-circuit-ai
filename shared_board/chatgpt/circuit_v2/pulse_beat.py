"""Single BEAT revision. Count an event once at its observation boundary.

Compute the difference due to a transient event on the same previous
state at a reference duration. The rest of the flow follows measured time.
The explicit clock and the noise current are always in the background.
"""
import torch
from beat_cell import Beat


class Pulse(Beat):
    def forward(self,x,previous=None,clamp=False):
        h=self.initial(x) if previous is None else previous
        dt=x[:,:,:1]+1.
        if clamp:
            dt=torch.ones_like(dt)
        silence=torch.cat((x[:,:,:1],x[:,:,1:7]*0.,x[:,:,7:]),-1)
        event=x[:,:,1:7].ne(0.).any(2,keepdim=True)
        bundle=(self.input(x),self.input(silence),dt,event)
        out=[]
        unit=torch.ones_like(dt[:,0])
        for full,base,d,pulse in zip(*(q.unbind(1) for q in bundle),strict=True):
            normal=self.step(full,h,unit)
            flow=self.step(base,h,d)
            still=self.step(base,h,unit)
            arrival=(flow+(normal-still)).clamp(-1.,1.)
            h=(normal if self.arm=="gru" else
               torch.where(d==1.,normal,torch.where(pulse,arrival,flow)))
            out.append(h)
        return self.read(torch.stack(out,1)),h
