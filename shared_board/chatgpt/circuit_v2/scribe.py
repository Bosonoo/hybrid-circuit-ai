"""One optical scan contact and a checked advance across an unchanging line.

No string or desired key crosses this module. The hand still receives the
trained V2K1R light contacts and the voltages from layer four. Correction
uses the same return conductances as the conversation task.
"""
from collections import namedtuple
import torch
from torch import nn
from torch.nn import functional as F
import contract as io
from mirror import Mirror,Written,region,bar,radiance
from pane_field import HEIGHT,WIDTH


Scribed=namedtuple("Scribed",Written._fields+("scribe",))


def centred(raw):
    return F.normalize(raw-raw.mean(1,keepdim=True),dim=1,eps=1.e-5)


def found(signal,reference):
    return (centred(signal)*reference).sum(1,keepdim=True).abs()>.995


def banner(light):
    return light[:,:16,16:32].flatten(1)


def row(light,position):
    p=position.clamp(0,32).long()
    first=128*(16+16*(p//16))+8*(p%16)
    j=torch.arange(128,device=light.device)
    return light.flatten(1).gather(1,first+128*(j//8)+(j%8))


def measure(cell):
    # Use the same normalization as the physical keyboard camera.
    x=(cell-cell[:,:1]).abs()
    return x/x.amax(1,keepdim=True).clamp_min(.025)


def agree(cell,effect):
    a=measure(cell)
    b=measure(effect)
    return (a-b).square().sum(1,keepdim=True)<1.e-4


class Scribe(Mirror):
    unverified=False
    rotate=False

    def __init__(self,seed):
        super().__init__(seed)
        self.source_mark=nn.Parameter(torch.zeros(1,256),requires_grad=False)
        self.line_end=nn.Parameter(torch.zeros(1,128),requires_grad=False)

    def initial(self,n):
        x=super().initial(n)
        return Scribed(*x,x.held.new_zeros(n,4))

    def dimensions(self,s):
        data=super().dimensions(s)
        data["state"]["copy"]=4
        return data

    def currents(self,obs,p,st):
        t=super().currents(obs,p,st)
        light=obs.pixels[:,0]
        ready=found(banner(light),self.source_mark)
        source=measure(row(light,st.scribe[:,:1]))
        if self.rotate:
            source=source.roll(1,0)
        return torch.cat((t[:,:64],torch.where(ready,source,t[:,64:192]),t[:,192:]),1)

    def tick(self,obs,st,text=None,valid=None,cut=False):
        if obs.pixels.shape[-2:]==(HEIGHT,WIDTH):
            obs,lens=self.observe_field(obs,st)
            st=st._replace(lens=lens)
        output,live,packet=super().tick(obs,st,text,valid,cut)
        light=obs.pixels[:,0]
        title=banner(light)
        active=found(title,self.source_mark)
        gain=(title.amax(1,keepdim=True)-title.amin(1,keepdim=True)).clamp_min(.025)
        focus=found(light[:,:8,:8].flatten(1),self.caret)
        fresh=obs.fresh[:,None]
        here=fresh&focus
        position,pending,debt,sent=st.scribe.split(1,1)
        start=row(light,position)
        stop=found(start,self.line_end)
        old=region(light,position)
        insertion=bar(radiance(old,gain))
        advance=bar(radiance(region(light,position+1.),gain))
        visual=agree(start,old)
        meter=torch.cat((insertion,advance,visual.float(),fresh.float()),1)
        response,fingers=self.confirmation(meter)
        choice=response.argmax(1,keepdim=True)
        down=(obs.keys[:,:io.K]>st.held[:,3:3+io.K]).any(1,keepdim=True)
        busy=debt>.5
        waiting=pending>.5
        test=(down|waiting)&~busy
        passed=test&here&(choice==0)
        disagree=test&here&(choice==1)
        wait=test&(~here|(choice==3))
        if self.unverified:
            passed=down
            disagree=torch.zeros_like(down)
            wait=torch.zeros_like(down)
        restored=busy&here&(insertion>.9)
        erase=busy&here&~restored&(sent<.5)&~obs.keys.bool().any(1,keepdim=True)
        pause=stop|~here|waiting|busy|(test&~passed)
        keys=torch.where(erase,fingers[1:2].softmax(-1),torch.zeros_like(output.keys))
        output=output._replace(keys=torch.where(active&pause,keys,output.keys),
                                modifiers=output.modifiers*(~(active&pause)))
        stored=torch.cat(((position+passed.float()).clamp_max(32.),wait.float(),
                     (disagree|(busy&~restored)).float(),(erase|((sent>.5)&~restored)).float()),1)
        return output,Scribed(*live,stored*active),packet
