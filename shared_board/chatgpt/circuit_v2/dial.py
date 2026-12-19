"""Joint focus and typing. No index, text, action sequence or crop coordinates from the app."""
import torch
from torch import nn
from torch.nn import functional as F

from compare_hand import Compare
import contract as io
from word_contact import unpack


TAB=io.KEYS.index("Tab")
ENTER=io.KEYS.index("Enter")
ROW=91
SIDE=19
SIZE=6


def contacts(strip,kernel):
    """Four near-field patches. Match both ink signs with the inherited app kernel."""
    n=len(strip)
    region=strip.reshape(n,3,SIDE,4,32).permute(0,3,1,2,4)[:,:,:,:,7:26]
    red,green,blue=region.unbind(2)
    tone=green-.5*(red+blue)
    top=tone[:,:,:2].mean((2,3))
    bottom=tone[:,:,-2:].mean((2,3))
    rim=((.5*(top+bottom)).abs()/.50).clamp(0.,1.)
    raw=(red-blue)[:,:,2:-2,2:-2].reshape(n*4,1,15,15)
    signal=F.conv2d(raw,kernel[:1]).abs()
    norm=(121.*F.avg_pool2d(raw.square(),11,stride=1)).clamp_min(.0001).sqrt()
    match=(signal/(norm*kernel[:1].norm().clamp_min(.0001))).amax((1,2,3))
    # A graded agreement current, followed by competition, before fitting.
    return ((match.reshape(n,4)-.65)/.25).clamp(0.,1.),rim


def spatial(icon,rim):
    x,y=icon.topk(2,1).values.unbind(1)
    a,b=rim.topk(2,1).values.unbind(1)
    return torch.stack((torch.ones_like(x),x,y,a,b,(icon*rim).amax(1)),1)


def voltage(signal,weights):
    return F.linear(signal,weights).softmax(-1)


def switch(keys,currents,allow,held):
    # The original ordinary-key decoder still converts voltages into edges.
    # This path has no way to hold a key down. It waits for actual release.
    free=allow&~(held>.5).any(1,keepdim=True)
    emitted=currents[:,1:]*free
    fingers=keys.clone()
    fingers[:,1+TAB]=torch.maximum(fingers[:,1+TAB],emitted[:,0])
    fingers[:,1+ENTER]=torch.maximum(fingers[:,1+ENTER],emitted[:,1])
    return fingers


class Dial(Compare):
    def __init__(self,seed):
        super().__init__(seed)
        self.dial=nn.Parameter(torch.zeros(3,SIZE),requires_grad=False)
        self.bypass=False

    def launch_sense(self,light):
        icon,rim=contacts(light[:,:,ROW:ROW+SIDE],self.filters)
        return spatial(icon,rim)

    def launch_view(self,light,obs,live):
        return self.launch_sense(light)

    def tick(self,obs,st,text=None,valid=None,cut=False):
        y,live,p=super().tick(obs,st,text,valid,cut)
        if cut or self.bypass:
            return y,live,p
        light=obs.pixels
        native=light.shape[-1]==128
        if not native:
            light=self.patch(light,live.lens[:,:6])
        currents=voltage(self.launch_view(light,obs,live),self.dial)
        _,_,_,ready,visible=unpack(live.retina)
        allow=(ready>.5)&(visible>.5)&(live.arm.permit>.5)&obs.fresh[:,None]&(live.pause.pending<.5)
        if not native:
            allow=allow&(live.lens[:,5:6]>.5)
        keys=switch(y.keys,currents,allow,obs.keys)
        return y._replace(keys=keys),live,p
