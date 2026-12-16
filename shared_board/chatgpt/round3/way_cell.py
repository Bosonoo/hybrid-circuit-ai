"""R3WAY. A spoken request can power several terminals on a single hand field."""
from pathlib import Path
from typing import NamedTuple
import os
import sys
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from stance_runtime import (Careful,Studio,DEFAULT,TAGS,Player,weights,identity,ARCHIVE,
                            digest,fitted,motor)
from canvas_cell import (INK,HAND,Trail,tip,checksum,SIDE,OCC)
from glyph_cell import tile,cosine,SOUND
from stance_cell import Stance
from relay_exam import load as optics
from relay_cell import SOURCE
from flood_cell import sides
from flood_world import VECTORS,ARRIVE,WAIT

CODE="R3WAY"
BASE=HAND+len(Trail._fields)
PATTERN,VOLT=BASE,BASE+1
LAWS=("live","fast","isolated","average","dark")
# q / (1-q) with q <= .946. This rounds up.
BOUND=18.


class Exposure(NamedTuple):
    source: torch.Tensor
    link: torch.Tensor
    rate: torch.Tensor


class Repeated(Stance):
    def competition(self,score,rail,sharp):
        if rail!=2 or not sharp:
            return super().competition(score,rail,sharp)
        # Multiple places may show the same object. The heard name must
        # still resolve to a single memory. Do not veto repeated instances.
        good=(score>self.threshold[2].sigmoid()).float()
        return good/good.sum(-1,keepdim=True).clamp_min(1.)


class Way(Careful):
    """All speech, drawing and travel use the same hand position and state."""
    def __init__(self,tag,dev,n,source,sight,stylus):
        super().__init__(tag,dev,n,source,sight,stylus)
        self.line=optics(tag[0]+"S"+tag[-1],dev)
        self.delta=torch.tensor((*VECTORS,(0,0),(0,0)),device=dev)

    def initial(self,n):
        head=super().initial(n)
        z=head[INK]
        return (*head,z.new_zeros(n,256),z.new_zeros(n,SIDE,SIDE,1))

    def act(self,state,idx,visual,outcome):
        # Only a point request that located its referent drives a terminal.
        # Store the recalled optical pattern, never a route or destination ID.
        point=outcome.point
        enable=point.sum(1).gt(.5)&visual
        bank=state[INK].index_select(0,idx)[:,:,SOUND:OCC]
        asked=(outcome.heard[:,:1] @ bank).squeeze(1)
        state[PATTERN].index_copy_(0,idx,asked*enable[:,None])
        blank=outcome._replace(point=torch.zeros_like(point))
        signal=super().act(state[:BASE],idx,visual,blank)
        return signal._replace(target=torch.where(enable,point.argmax(1),-1))

    def project(self,state,cards,rgb):
        # No labels, object addresses, source or goal count are inputs.
        # The same photo match applied in parallel to all nine windows.
        ink=tile(cards[:,1])
        k=cosine(state[PATTERN][:,None],ink).squeeze(1)
        light=k>self.sight.threshold[2].sigmoid()
        x,wire,speed=self.line.opto(rgb)
        src=torch.zeros_like(x)
        i,j=self.centre.unbind(1)
        src[:,j,i,0]=SOURCE*light
        src=src*wire.gt(0)
        return Exposure(src,wire,speed)

    def step(self,x,state,extras=None):
        if len(state)==BASE:
            # Ordinary strokes take their usual one motor tick.
            return super().step(x,state,extras)
        if x is not None:
            out,body,info=super().step(x,state[:BASE],extras)
            return out,(*body,*state[BASE:]),info
        view,law=extras
        assert law in LAWS
        live=state[PATTERN].amax(1).gt(.5)
        view=view._replace(source=view.source*live[:,None,None,None])
        if law=="dark":
            view=view._replace(source=view.source*0.)
        op={"average":"A","isolated":"cut"}.get(law)
        old=state[VOLT]
        volts=self.line.step(view,old,op)
        # Changing the picture can leave a persuasive but obsolete gradient.
        # Bound the current error relative to equilibrium for this very view.
        change=(volts-old).abs().amax((1,2,3))
        error=BOUND*change
        hand=tip(state[:BASE])
        who=torch.arange(len(old),device=old.device)
        i,j=hand.position.unbind(1)
        local=tuple(p[who,j,i,0] for p in sides(volts))
        values=torch.stack((*local,view.source[who,j,i,0]),-1)
        best,option=values.max(1)
        # This is the same largest-neighbour, local stop and learned wait
        # comparison as in Relay.direction, without the monotone log scaling.
        limit=self.line.threshold.exp()
        ready=(best>limit+error)&(error<.025*best)
        if law=="fast":
            ready=best>limit
        ready &= live
        choice=torch.where(ready,option,WAIT)
        delta=self.delta[choice]
        xy=(hand.position+delta).clamp(0,SIDE-1)
        updated=hand._replace(position=xy,last=delta)
        asked=torch.where(choice[:,None].eq(ARRIVE),0.,state[PATTERN])
        nxt=(*state[:HAND],*updated,asked,volts)
        return choice,nxt,(best,change)


class Journey(Studio):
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
        self.model=Way(tag,dev,batch,source,sight,hand)
        self.stream=Player(self.model,batch)
        self.parts=dict(**identity(self.model),field=checksum(self.model.line))
        checks=[ARCHIVE,tag,str(batch),self.layer,*self.parts.values()]
        self.identity=digest(".".join(checks).encode())
        self.clear()
        self.size=sum(x.nbytes for x in self.all_numeric())

    @torch.inference_mode()
    def begin(self,position=None):
        self.clear()
        if position is not None:
            if (position.shape!=(self.batch,2) or position.min()<0 or
                    position.max()>=SIDE or position.dtype!=torch.long):
                raise ValueError("Invalid cursor.")
            self.position.copy_(position)

    def all_numeric(self):
        # Keep the ordinary validator and its slow-weight position.
        return (*self.state[:BASE],self.model.weight,*self.state[BASE:])

    @property
    def position(self):
        return tip(self.state[:BASE]).position

    @torch.inference_mode()
    def project(self,cards,rgb):
        return self.model.project(self.state,cards,rgb)

    @torch.inference_mode()
    def tick(self,view,law="live"):
        choice,nxt,measured=self.model.step(None,self.state,(view,law))
        for i in (HAND+3,HAND+4,PATTERN,VOLT):
            self.state[i].copy_(nxt[i])
        return choice,measured
