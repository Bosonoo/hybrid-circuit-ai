"""H1. A new internal current to the same word generator and hand."""
import collections
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from associations import Association,Links,widths,STEPS
from companion import State,Session,Companion,separate,streams
from lessons import WORK
from retina import Optic


class Connected(collections.namedtuple("Connected",(*State._fields,"metric","coupling","influence"))):
    __slots__ = ()

    @property
    def optic(self):
        return Optic(self.image,self.positions,self.age,self.done)

    @property
    def links(self):
        return Links(self.metric,self.coupling)


class Relational(Companion):
    budget = STEPS

    def __init__(self,arm,c,seed):
        super().__init__(arm,c,seed)
        torch.manual_seed(seed+714241)
        h,z = self.widths[1],self.command.width
        self.relations = Association(arm,h,z,seed,widths(arm,h,z))

    def start(self,n):
        prior = super().start(n)
        return Connected(*prior,*self.relations.start(n),torch.zeros_like(prior.intention))

    def activation(self,x,fixed):
        return (x*fixed[3]).tanh() if self.arm=="C" else x

    def listen_once(self,q,state,rgb,fixed,command_fixed,ink_fixed,geometry=None,shuffle=None,params=None):
        # One ordinary message clock advances every population. The new
        # current can change existing drives but cannot emit a word, step
        # the hand or set a velocity. No prompt or label-specific code.
        t,_ = super().listen_once(q,state,rgb,fixed,command_fixed,ink_fixed,geometry,None)
        x = self.wires(q[...,0].long()).tanh()
        h = self.activation(t.state.voltage,fixed[1])
        r = self.relations(x,q,self.pos,h,state.links,params,self.budget)
        context = torch.lerp(t.context,r.voice,r.amount)
        z = self.activation(t.state.intention,command_fixed)
        influence = r.amount*(r.signal-z)
        # The same continuous gate blends the voice and sensory input.
        # When it wins the old internal drawing drive gives way.
        # The hand reads contact directly even when the movement link
        # is quiet. Inhibit both outputs of the displaced drawing drive.
        keep = r.amount<.5
        command = t.state.program
        press = torch.where(keep[:,None],command[:,:,4:],-1.)
        st = t.state._replace(link=t.state.link*keep,program=torch.cat((command[:,:,:4],press),2))
        live = Connected(*st,*r.links,influence)
        return t._replace(state=live,context=context),self.sense(live,rgb,command_fixed,shuffle)

    def sense(self,state,rgb,command_fixed,shuffle=None):
        z = self.activation(state.intention,command_fixed)+state.influence
        drive = self.to_hand(z)
        colour,light = separate(rgb)
        return streams(self.hand.sense(colour,drive if shuffle is None else drive[shuffle]),light)


class Blended(Relational):
    """Q1R. Same parameters. Keep the share continuous on all events."""
    def __init__(self,arm,c,seed):
        super().__init__(arm,c,seed)
        self.edit.continuous = True


class Linked(Session):
    def __init__(self,net,codec):
        super().__init__(net,codec)
        self.params = net.relations.physical()

    def observe(self,prompts,state=None,frame=None,shuffle=None,geometry=None):
        if state is None:
            state = self.net.start(len(prompts))
        return self.net.listen_once(self.tensor(prompts),state,frame,self.fixed,
                                    self.command_fixed,self.ink_fixed,geometry,shuffle,self.params)


def base(name,c,device,prefix):
    item = torch.load(WORK/f"{prefix}_{name}.pt",map_location="cpu",weights_only=True)
    assert item["meta"]["name"]==name
    net = Relational(name[0],c,int(name[1]))
    result = net.load_state_dict(item["model"],strict=False)
    assert result.missing_keys and all(k.startswith("relations.") for k in result.missing_keys)
    assert not result.unexpected_keys
    return net.to(device),item["meta"]


def load(name,c,device,prefix="H1",model=None):
    obj = torch.load(WORK/f"{prefix}_{name}.pt",map_location="cpu",weights_only=True)
    if model is None:
        model = Blended if prefix=="Q1R" else Relational
    net = model(name[0],c,int(name[1]))
    net.load_state_dict(obj["model"],strict=True)
    assert name==obj["meta"]["name"]
    return net.to(device).eval(),obj["meta"]
