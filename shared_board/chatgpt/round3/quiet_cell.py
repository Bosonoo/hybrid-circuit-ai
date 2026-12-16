"""R3WAYR. A signed, distance-limited confidence signal for the same field."""
from pathlib import Path
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from way_cell import (Way,Journey,HAND,BASE,VOLT,PATTERN,BOUND,WAIT,
                     ARRIVE,tip,sides,TAGS,DEFAULT,weights,motor,fitted,Repeated,
                     identity,ARCHIVE,digest,checksum,Player,os,SIDE)
from way_world import laws as base

CODE="R3WAYR"
SALTS=(497273,698227)
Q=.9461
WIDTH=8
GROUPS=12


def laws(style):
    return base(style)+(("original","global","shells") if style in ("gate","trade") else ())


def bands(dev):
    # Bin b contains offsets up to 1+8*(b+1). A changed value cannot affect
    # a candidate one wire from the cursor in fewer than distance-1 steps.
    # Include all remaining mass after the final bin, never truncate it.
    sequence=Q**(1+WIDTH*torch.arange(GROUPS,device=dev,dtype=torch.float64))/(1.-Q)
    sequence[:-1]=sequence[:-1]-sequence[1:]
    return sequence.float()


def bound(delta,i,j,x,y,mass):
    offset=(i-x[:,None,None]).abs()+(j-y[:,None,None]).abs()
    index=((offset-2).clamp_min(0)//WIDTH).flatten(1)
    d=delta.flatten(1)
    signed=torch.stack((d,-d),1)
    peaks=delta.new_zeros((len(d),2,GROUPS))
    peaks.scatter_reduce_(2,index[:,None].expand_as(signed),signed,reduce="amax")
    reach=peaks.cummax(-1).values
    return ((reach*mass).sum(-1)+1.e-6).unbind(1)


class Local(Way):
    error_scale=1.

    def __init__(self,*args):
        super().__init__(*args)
        axis=torch.arange(SIDE,device=self.dev)
        self.j,self.i=torch.meshgrid(axis,axis,indexing="ij")
        self.mass=bands(self.dev)

    def step(self,x,state,extras=None):
        if x is not None or len(state)==BASE:
            return super().step(x,state,extras)
        view,law=extras
        if law=="original":
            a,nxt,(best,diff)=super().step(x,state,(view,"live"))
            return a,nxt,(best,BOUND*diff)
        live=state[PATTERN].amax(1).gt(.5)
        view=view._replace(source=view.source*live[:,None,None,None])
        if law=="dark":
            view=view._replace(source=view.source*0.)
        op={"average":"A","isolated":"cut"}.get(law)
        old=state[VOLT]
        volts=self.line.step(view,old,op)
        hand=tip(state[:BASE])
        x,y=hand.position.unbind(1)
        change=volts-old
        if law=="global":
            up=BOUND*change.amax((1,2,3)).clamp_min(0.)+1.e-6
            down=BOUND*(-change).amax((1,2,3)).clamp_min(0.)+1.e-6
        else:
            up,down=bound(change,self.i,self.j,x,y,self.mass)
        err=torch.maximum(up,down)
        who=torch.arange(len(old),device=old.device)
        near=tuple(p[who,y,x,0] for p in sides(volts))
        values=torch.stack((*near,view.source[who,y,x,0]),-1)
        best,option=values.max(1)
        runner=values.topk(2,dim=1).values[:,1]
        # Distinct nonzero steady values of the saturated max rule are
        # separated by at least a factor of .94. Ties are equally short.
        lower=best-down
        high=best+up
        enough=(lower>runner+up)|(lower>.94*high)
        ready=(lower>self.line.threshold.exp())&enough
        if law in ("shells","average"):
            ready=(best>self.line.threshold.exp()+err)&(err<.025*best)
        if law=="fast":
            ready=best>self.line.threshold.exp()
        choice=torch.where(ready&live,option,WAIT)
        delta=self.delta[choice]
        updated=hand._replace(position=(hand.position+delta).clamp(0,SIDE-1),last=delta)
        asked=torch.where(choice[:,None].eq(ARRIVE),0.,state[PATTERN])
        nxt=(*state[:HAND],*updated,asked,volts)
        return choice,nxt,(best,err)


class LocalTrip(Journey):
    @torch.inference_mode()
    def __init__(self,tag=DEFAULT,batch=1,dev="cpu",source=None):
        if tag not in TAGS or not 1<=batch<=128:
            raise ValueError("Unknown circuit or session size.")
        self.tag,self.batch,self.layer,self.dev=tag,batch,CODE,dev
        if source is None:
            source=weights(int(tag[1]),Path(os.environ.get(
                "CIRCUIT_NETS",Path.home()/"Downloads/v1_run3_nets.tar")))
        sight=Repeated(tag[0]).to(dev)
        sight.load_state_dict(fitted(tag[0]+"I"+tag[1],dev).state_dict())
        sight.eval().requires_grad_(False)
        hand=motor(tag[0]+"PE"+tag[1],dev)
        self.model=Local(tag,dev,batch,source,sight,hand)
        self.stream=Player(self.model,batch)
        self.parts=dict(**identity(self.model),field=checksum(self.model.line))
        checks=[ARCHIVE,tag,str(batch),self.layer,*self.parts.values()]
        self.identity=digest(".".join(checks).encode())
        self.clear()
        self.size=sum(x.nbytes for x in self.all_numeric())
