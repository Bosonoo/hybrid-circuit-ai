"""One continuous FORESHADOW author with the existing visual keyboard and hand.

Contact interruption retains its old trained intake. The language logits at
an ordinary post have no clause, lexical assignment or permission injection.
No interface to a real keyboard, cursor or application is implemented.
"""
from pathlib import Path
from types import SimpleNamespace
import json
import sys
import numpy as np
import torch
from tokenizers import Tokenizer
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bookstand_cell as b
import penrest_cell as pen
import foldoutr_cell as retina
from foreshadow_cell import Author,ARMS
from seafold_wire import flat

LARGE="onceballadlarge"


class Sensory:
    def __init__(self,eye,alphabet,interrupt):
        self.old=eye
        self.tokenizer=alphabet
        self.control=interrupt

    def encode(self,line):
        if not line:return None
        seq=[x+8 for x in self.tokenizer.encode(line).ids]
        if not seq or not 8<=min(seq)<=max(seq)<4096:return None
        # These last three observations are read only for the special case of
        # a new message during contact. A quiet ordinary answer must be learned.
        drive=self.control(pen.padded([seq]),True).softmax(1)[0]
        assert drive.shape==(3,)and torch.isfinite(drive).all()
        return b.ink.Turn([0,1,*seq,3,2],np.zeros(1,np.float32),drive.detach().numpy())

    def see(self,rgb,age,pair):
        if age:return None
        return self.encode(retina.observe(self.old,rgb,pair))


class Direct:
    # Preserve the existing output interface. No message-dependent signal can
    # reach the writer here. Language and association tensors are in the author.
    def gather(self,x,r):
        z=x.new_zeros(len(x),1)
        return z,z

    def initial(self,n):return torch.zeros(n,1,1,1)

    def commit(self,token,x):return x

    def currents(self,raw,optic,choice,first,tails):
        return raw,optic,tails


def compose(model,control,pen,eye,alphabet,mask):
    model.requires_grad_(False).eval()
    control.requires_grad_(False).eval()
    sense=Sensory(eye,Tokenizer.from_buffer(alphabet),control)
    port=b.GlyphPort(SimpleNamespace(read_bytes=lambda:alphabet))
    return b.Companion(model,Direct(),sense,port,pen,mask)


def encode(policy,pair,alphabet,i,arm):
    assert policy.clock.net.arm==arm in ARMS and i in (1,2,3)
    assert type(policy.readout)is Direct
    assert policy.hand.kind=="rc"and policy.hand.clock is False
    assert np.array_equal(policy.hand.w,policy.sensor.old)
    header=dict(revision=1,arm=arm,seed=i)
    values={"metadata":np.frombuffer(json.dumps(header,sort_keys=True).encode(),np.uint8),
            "eye":policy.sensor.old,"legal":policy.mask.numpy(),"calibration":pair.template,"examples":pair.count,
            "alphabet":np.frombuffer(alphabet,np.uint8)}
    for role,net in (("author",policy.clock.net),("intake",policy.sensor.control)):
        for name,t in net.state_dict().items():
            values[role+"_"+name]=t.detach().cpu().numpy()
    for k,a in policy.hand.p.items():values["motor_"+k]=a
    assert all(isinstance(x,np.ndarray)and x.dtype.kind in "biuf" for x in values.values())
    return values


def describe(policy,pair):
    count=lambda q:sum(v.numel()for v in q.parameters())
    model=policy.clock.net
    return dict(writer=count(model),training_only=count(model.intent.teacher),interrupt=count(policy.sensor.control),
                hand=sum(a.size for a in policy.hand.p.values()),eye=policy.sensor.old.size,
                template=pair.template.size+pair.count.size,activity=policy.clock.buf.numel(),
                spelling=flat(model),interface=flat(policy.sensor.control))


def load(file,seal):
    if b.sha(file)!=seal:raise ValueError("wrong bundle")
    with np.load(file,allow_pickle=False)as z:
        assert len(z.files)==len(set(z.files))
        data=dict(z)
    hdr=json.loads(data["metadata"].tobytes())
    arm,i=hdr["arm"],hdr["seed"]
    assert arm in ARMS and i in (1,2,3)and hdr["revision"]==1
    core=b.Refrain("large",False,1)
    author=Author(b.Author(b.Longview(core,"fade",False),"open",False),arm,False)
    interrupt=b.onset(i,"rc")
    for role,net in (("author",author),("intake",interrupt)):
        state={k[len(role)+1:]:torch.from_numpy(a)for k,a in data.items() if k.startswith(role+"_")}
        net.load_state_dict(state,strict=True)
    pen=b.Hand.__new__(b.Hand)
    pen.p={k[6:]:a for k,a in data.items()if k.startswith("motor_")}
    pen.w=data["eye"]
    pen.kind="rc"
    pen.clock=False
    alphabet=data["alphabet"].tobytes()
    pair=b.Pair(data["calibration"],data["examples"])
    live=compose(author,interrupt,pen,pen.w,alphabet,torch.from_numpy(data["legal"]))
    assert b.signatures(data)==b.signatures(encode(live,pair,alphabet,i,arm))
    return live,pair,i,arm
