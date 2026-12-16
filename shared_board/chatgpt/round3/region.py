"""R3TR. Learn a word current at each side of an anonymous pair of terminals."""
import json
from pathlib import Path
import sys

import torch
from torch import nn

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from trail import Propagation, base_model, HOME, OUT, checksum
from gesture_model import Unit
from exchange import WIDTH,TOKENS,EMB
from region_practice import lexicon,render

CODE="R3TR"
SIZES={"C":(48,52),"G":(38,36)}
CUE=32
TAGS=tuple(a+m+s for s in "123" for m in ("PE","PB") for a in "CG")


class Listener(nn.Module):
    def __init__(self,family,ordered):
        super().__init__()
        self.ordered=ordered
        w,h=SIZES[family]
        self.letter=nn.Embedding(32,EMB,padding_idx=0)
        self.token=Unit(family,WIDTH*EMB,w)
        self.soma=nn.Linear(w,1)
        # Exact, deterministic index into trainable synapses. An unseen
        # spelling has no trained current. It still competes as an operand.
        digits=32**torch.arange(WIDTH)
        spell=torch.tensor([render(k)[1][0].tolist() for k in lexicon()])
        known=(spell*digits).sum(-1).sort().values
        assert known.unique().numel()==known.numel() and known.min()>0
        self.register_buffer("digits",digits)
        self.register_buffer("known",torch.cat((known,torch.tensor([2**61]))))
        self.words=nn.Embedding(len(known)+1,CUE,padding_idx=0)
        self.combine=Unit(family,3*CUE,h)
        self.out=nn.Linear(h,5)
        self.register_buffer("upper",torch.ones(TOKENS,TOKENS,dtype=torch.bool).triu(1))
        with torch.no_grad():
            self.words.weight.mul_(.35)
            self.out.bias.zero_()
            self.out.bias[0]=.65

    def exposure(self,words):
        code=(words*self.digits).sum(-1)
        index=torch.searchsorted(self.known,code)
        label=torch.where(self.known[index]==code,index+1,0)
        return self.words(label).tanh()

    def forward(self,words):
        on=words[...,0]!=0
        response=self.token(self.letter(words).tanh().flatten(-2))
        score=self.soma(response).squeeze(-1)
        valid=on[...,None,:]&on[...,None]&self.upper
        gain=2. if self.training else 4.
        z=(score[...,None,:]+score[...,None])*gain
        a=z.masked_fill(~valid,-1.e4).flatten(-2).softmax(-1).view_as(z)*valid
        u=a.sum(-1)
        v=a.sum(-2)
        # Before, between and after the pair, averaged over soft pairs.
        # With no pair, each token sends the same current to each region.
        before=u.sum(-1,keepdim=True)-u.cumsum(-1)
        after=v.cumsum(-1)-v
        middle=1.-before-after-u-v
        regions=torch.stack((before,middle,after),-2)
        tied=(1.-u-v).unsqueeze(-2).expand_as(regions)/3.
        if self.ordered:
            regions=torch.where(on.sum(-1)[...,None,None]>=2,regions,tied)
        else:
            regions=tied
        current=(regions @ self.exposure(words)).tanh()
        drive=self.out(self.combine(current.flatten(-2)))
        sense,write,orient,speed,bias=drive.unbind(-1)
        side=(gain*orient).sigmoid()[...,None,None]
        flow=side*a+(1.-side)*a.transpose(-1,-2)
        pace=(1.+gain*(speed+.5*bias.tanh())).sigmoid()
        return flow,(gain*sense).sigmoid(),(gain*write).sigmoid(),pace


def build(tag):
    assert tag in TAGS
    return Listener(tag[0],tag[2]=="E")


def create(tag,dev,train=False,code=CODE):
    with torch.no_grad():
        body=base_model(tag[0]+"PE"+tag[-1],"cpu","D").to(dev)
    torch.manual_seed(675667+int(tag[-1]))
    listener=build(tag).to(dev)
    if not train:
        result=json.loads((OUT/code/(tag+"_fit.json")).read_text())
        listener.load_state_dict(torch.load(HOME/code/(tag+".pt"),weights_only=True,map_location=dev))
        assert checksum(listener)==result["model"] and checksum(body)==result["body"]
    return Propagation(body,listener).train(train)
