"""Personal contact geometry. Two spelling responses and three real voltages.

Only the representation inside the existing 2,160 personal currents changes.
A stored value is the measured light itself. No palette or word vocabulary.
"""
from dataclasses import dataclass
import torch
from alias_memory import ROWS,SIZE
from chipview import Hush
import twin


D=2*ROWS+3


@dataclass(frozen=True)
class Analog:
    n:int
    crossing:float=.95
    protect:bool=True

    def __post_init__(self):
        if not 1<=self.n<=ROWS*SIZE//(D+1):
            raise ValueError("outside fixed memory")

    def empty(self,key):
        return key.new_zeros((len(key),ROWS,SIZE))

    def unpack(self,w):
        z=w.flatten(1)
        content=z[:,:self.n*D].unflatten(1,(self.n,D))
        return content,z[:,self.n*D:self.n*(D+1)],z[:,self.n*(D+1):]

    def match(self,w,key):
        rows,_,_=self.unpack(w)
        score,index=twin.rate(key[:,None],rows).max(1,keepdim=True)
        return score>=self.crossing,index,score

    def acquire(self,w,key,rgb,write,read):
        rows,credit,spare=self.unpack(w)
        hit,index,_=self.match(w,key)
        index=torch.where(hit,index,credit.argmin(1,keepdim=True))
        mask=index==torch.arange(self.n,device=w.device)
        update=write&mask
        replacement=torch.cat((key,rgb.clamp(0.,1.)),1)
        contents=torch.where(update[:,:,None],replacement[:,None],rows)
        refresh=hit&read&~write if self.protect else torch.zeros_like(hit)
        usage=torch.where(write,credit*.95,credit)
        usage=torch.where(update|(refresh&mask),1.,usage)
        return torch.cat((contents.flatten(1),usage,spare),1).reshape_as(w)

    def response(self,w,key):
        rows,_,_=self.unpack(w)
        hit,index,score=self.match(w,key)
        signal=rows.gather(1,index[:,:,None].expand(-1,1,D))[:,0,-3:]
        return hit,signal,score,hit.float()

    def many(self,w,key):
        rows,_,_=self.unpack(w)
        peak,index=twin.rate(key[:,:,None],rows[:,None]).max(2,keepdim=True)
        colour=rows.gather(1,index.expand(-1,-1,D))[...,-3:]
        hit=peak>=self.crossing
        return hit,colour,peak,hit.float()


class Direct16(Hush):
    field=Analog(16)


class Direct40(Hush):
    field=Analog(40)


def parts(field,w):
    return twin.unpack(w) if isinstance(field,twin.Twin) else field.unpack(w)


def different(field,before,after):
    a,b,c=parts(field,before)
    d,e,f=parts(field,after)
    return (a!=d).flatten(1).any(1)|(c!=f).any(1),(b!=e).any(1)
