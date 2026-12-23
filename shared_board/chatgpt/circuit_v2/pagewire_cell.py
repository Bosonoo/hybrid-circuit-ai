"""PAGEWIRE. One writer, an optional relay inside its answer and one rendered keyboard.

No exam identities, timing labels or correct words on a post. The same
numerical checkpoint has three fixed evaluation configurations. The
choice of which comparison to run is made once before the visit.
"""
from pathlib import Path
import sys
import json
import numpy as np
import torch
from torch import nn
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bookroom_cell as parent
from bookroom_cell import b,shell
import lampdesk_cell as prior
import relaytime_cell as time
from bridgework_cell import Coupling
from knotwork_cell import Letters,make
from knotwork_cases import expose

ARMS=("single","double","timed")
VOCAB=131


class Sensory(prior.Sensory):
    def __init__(self,old,abc,control,words):
        super().__init__(old,abc,control)
        assert len(words)==len(set(words))==VOCAB and words==sorted(words)
        self.table={word:i for i,word in enumerate(words)}

    def encode(self,line):
        z=super().encode(line)
        if z is None:return None
        x,r=expose([line],self.table)
        return z._replace(contacts=x[0],lag=np.concatenate((r[0],z.lag)))


class Spelling(nn.Module):
    """One spelling impulse on the first piece, survival by real echoes."""
    def __init__(self,i,arm,letters):
        super().__init__()
        assert arm in ARMS
        self.arm=arm
        self.net=make(i,"recent",VOCAB)
        self.pref=Coupling(VOCAB)
        self.stop=time.Stop()
        spec=Letters(letters)
        self.width=spec.last
        self.register_buffer("terms",spec.terms)
        self.register_buffer("letters",letters)
        self.register_buffer("table",letters[:,:self.width].T.contiguous())
        self.register_buffer("matrix",spec.addr[:self.width].flatten(0,1))
        self.gain=spec.gain

    def gather(self,x,r):
        assert r.size(1)==VOCAB+3
        age=r[:,:VOCAB]
        s=self.net.hear(x)
        gate=self.pref(torch.cat((s[:,0],age),1))
        if self.arm=="timed":drive,n=time.until(self.net,s,age,self.stop)
        else:
            state=time.begin(self.net,s,age)
            length=1 if self.arm=="single"else 2
            for d in range(1,length+1):
                state,drive,_=time.pass_once(self.net,state,d)
            n=torch.full((len(x),),length,dtype=torch.long)
        return torch.cat([gate,n[:,None].float()],1),drive.softmax(1)

    def initial(self,n):
        return self.matrix.new_zeros(n,self.width-1,1,VOCAB)

    def currents(self,raw,optic,choice,first,tails):
        # Deeper calls advance the reading field only. Every real emitted
        # piece advances the same author and the surviving spelling impulses.
        permission=optic[:,:1]*first.float()[:,None]
        start=(choice*permission)[:,None,None,:]
        active=torch.cat((start,tails),1)
        extra=self.gain*(active.flatten(1)@self.matrix)
        return raw.index_add(1,self.terms,extra),permission,active

    def commit(self,token,active):
        return active[:,:-1]*(self.table[None,:-1,None,:]==token[:,None,None,None])


def attach(companion,words,layer):
    sensor=companion.sensor
    companion.sensor=Sensory(sensor.old,sensor.tokenizer,sensor.control,words)
    companion.readout=layer.requires_grad_(False).eval()
    return companion


def encode(policy,pair,alphabet,i):
    assert type(policy.readout)is Spelling and type(policy.sensor)is Sensory
    assert parent.branch(policy.clock.net)=="linked"
    front=policy.sensor
    view=prior.compose(policy.clock.net,front.control,policy.hand,front.old,alphabet,policy.mask)
    values=parent.encode(view,pair,alphabet,i,"linked")
    words=list(front.table)
    values["lexicon"]=np.frombuffer(json.dumps(words,separators=(",",":")).encode(),np.uint8)
    for name,t in policy.readout.state_dict().items():
        values["relay_"+name]=t.detach().cpu().numpy()
    assert all(v.dtype.kind in "biuf" for v in values.values())
    return values


def describe(policy,pair):
    result=parent.describe(policy,pair)
    layer=policy.readout
    size=lambda net:sum(q.numel()for q in net.parameters())
    result.update(links=size(layer.net),stop=size(layer.stop),switch=size(layer.pref),
          temporary=layer.net.size,retained=2+VOCAB+layer.initial(1).numel(),
          wires=sum(z.numel()for z in layer.buffers()),vocabulary=VOCAB)
    assert result["links"]==21353 and result["switch"]==263 and result["stop"]==313
    return result


def load(file,seal,condition):
    if b.sha(file)!=seal:raise ValueError("wrong bundle")
    with np.load(file,allow_pickle=False)as z:
        assert len(z.files)==len(set(z.files))
        data=dict(z)
    hdr=json.loads(data["metadata"].tobytes())
    a,i=hdr["arm"],hdr["seed"]
    assert a=="linked" and condition in ARMS and i in (1,2,3)and hdr["revision"]==1
    author=shell(i,a,torch.from_numpy(data["author_interaction.cols"]))
    interrupt=b.onset(i,"rc")
    for role,net in (("author",author),("intake",interrupt)):
        state={k[len(role)+1:]:torch.from_numpy(v)for k,v in data.items() if k.startswith(role+"_")}
        net.load_state_dict(state,strict=True)
    pen=b.Hand.__new__(b.Hand)
    pen.p={k[6:]:v for k,v in data.items()if k.startswith("motor_")}
    pen.w=data["eye"]
    pen.kind="rc"
    pen.clock=False
    alphabet=data["alphabet"].tobytes()
    pair=b.Pair(data["calibration"],data["examples"])
    live=prior.compose(author,interrupt,pen,pen.w,alphabet,torch.from_numpy(data["legal"]))
    words=json.loads(data["lexicon"].tobytes())
    layer=Spelling(i,condition,torch.from_numpy(data["relay_letters"]))
    tensors={k[6:]:torch.from_numpy(v)for k,v in data.items() if k.startswith("relay_")}
    assert all(torch.equal(tensors[k],x)for k,x in layer.named_buffers())
    layer.load_state_dict(tensors,strict=True)
    attach(live,words,layer)
    assert b.signatures(data)==b.signatures(encode(live,pair,alphabet,i))
    return live,pair,i,condition
