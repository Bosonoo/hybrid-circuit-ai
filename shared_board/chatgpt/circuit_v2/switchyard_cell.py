"""SWITCHYARD. The same conditional conductances on two different sets of wires."""
import torch
from torch import nn
from caravan_cell import Plan,WIDTH,read,decision
from bookplate_cell import last_voltage,optical

METHODS=("local","across")
DRIVES=("live","input")
SELF=1.5


def address(q,g,method):
    # Each store has three equal feature blocks. Apply the same learned
    # 3 by 3 transform to either physical axis, with identical arithmetic.
    assert method in METHODS and WIDTH%3==0
    x=q.reshape(-1,3,3,WIDTH//3)
    if method=="local":
        x=x.transpose(1,2)
    y=torch.bmm(g,x.reshape(-1,3,WIDTH)).view_as(x)
    if method=="local":
        y=y.transpose(1,2)
    return y.reshape_as(q)


class Track(Plan):
    def __init__(self):
        super().__init__()
        self.trace=nn.Linear(WIDTH,1)
        self.links=nn.Linear(WIDTH,9)
        self.register_buffer("self_bias",SELF*torch.eye(3))

    def receive(self,x,valid,prior=None):
        # The serial path for the three stops, traveller and decision is
        # exactly as in CARAVAN. A sixth leaky row remembers request context.
        v=torch.tanh(self.coil(x))
        rate=torch.cat((self.open(v).sigmoid(),self.trace(v).sigmoid()),2)*valid.unsqueeze(-1)
        if prior is None:
            prior=x.new_zeros(len(x),6,WIDTH)
        for u,r in zip(v.unbind(1),rate.unbind(1)):
            inp=torch.cat((u[:,None].expand(-1,3,-1),prior[:,2:4],u[:,None]),1)
            prior=prior+r.unsqueeze(-1)*(inp-prior)
        return prior

    def resolve(self,q,method,bypass=False):
        g=(self.links(q[:,5]).view(-1,3,3)+self.self_bias).softmax(2)
        raw=q[:,[4,3,2]]
        z=raw if bypass else address(raw,g,method)
        return (self.do(q[:,0]),self.actor(q[:,1]),self.site(z)),g

    def forward(self,x,mask,method,prior=None):
        q=self.receive(x,mask,prior)
        return self.resolve(q,method)[0]


def signals(actor,x):
    net=actor.net.net
    volts,tail=last_voltage(net,x,net.initial(len(x)))
    return {k:optical(net,actor.net.reader.shape,x,volts,k) for k in DRIVES},tail


def perceive(actor,rgb):
    parts,message=read(actor,rgb)
    if not parts:
        return None,None,message
    x=torch.tensor([parts])
    z,tail=signals(actor,x)
    return (z,x>=8),tail,message


def decide(cell,data,drive,method):
    if data is None:
        return [0]*5,[0]*5,None,[]
    z,valid=data
    q=cell.receive(z[drive],valid)
    a,g=cell.resolve(q,method)
    b,_=cell.resolve(q,method,True)
    return (decision(a)[0].tolist(),decision(b)[0].tolist(),q,g.flatten().tolist())
