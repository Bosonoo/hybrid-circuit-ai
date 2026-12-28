"""TOWNHALL. Load a single verified 52M research writer and advance it offline.

No file lookup for parent studies, prompt template, owner text cache or answer vocabulary.
All input here is a direct language check in the existing restricted laboratory alphabet.
"""
from pathlib import Path
import sys,hashlib,io,re
from types import SimpleNamespace
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tokenizers import Tokenizer
import torch
from torch import nn
from refrain_cell import Refrain
from longview_cell import Longview
from scriptorium_cell import Writer
from spotlight_cell import Filter
from followspotlive_cell import Focus,Pulse,Talk as BatchTalk,pack
from damask_fit import Links
from loom_cell import Surface
from brocade_cell import Relay
from bobbin_cell import Drive
from treadle_cell import Advance
from threader_cell import Gate
from ballotbox_cell import Receiver,Vote
from switchplate_cell import Contact
from workorder_cell import Talk
from foyer_teach import routed

COUNT=52733417
FORMAT="TOWNHALL1"
VALUES=(28357,64*256,224)


def digest(raw):return hashlib.sha256(raw).hexdigest()


def verified(path,reference,max_bytes):
    if not re.fullmatch("[0-9a-f]{64}",reference)or not path.is_file()or path.resolve()!=path:
        raise ValueError("unrecognised package")
    with path.open("rb")as f:data=f.read(max_bytes+1)
    if len(data)>max_bytes or digest(data)!=reference:raise ValueError("file fingerprint mismatch")
    return torch.load(io.BytesIO(data),map_location="cpu",weights_only=True)


class Alphabet:
    def __init__(self,data,legal):
        self.t=Tokenizer.from_str(data)
        self.legal=legal
        assert len(legal)==4096 and legal[3]and not any(legal[:3])
        assert all(v in (True,False)for v in legal)

    def ids(self,text):
        result=tuple(8+k for k in self.t.encode(text).ids)
        if not result or max(result)>=4096 or self.decode(result)!=text:raise ValueError("unsupported text")
        return result

    def decode(self,pieces):
        return self.t.decode([x-8 for x in pieces if x>=8])


def build(book):
    author=Writer(Longview(Refrain("large",False,1),"fade",False),"open",False)
    author.goal=Focus(author.goal,Filter(),"select")
    net=nn.ModuleDict(dict(writer=author,floor=Links(book,"residual"),
                   relay=Relay(book),inlet=Drive(),treadle=Advance("carry"),
                   threader=Receiver(Gate("rc"),Vote("focus")),returning=nn.Linear(128,640,bias=False),
                   switchplate=Contact()))
    net.inlet.workorder="need"
    assert sum(v.numel()for v in net.parameters())==COUNT
    return net.eval().requires_grad_(False)


def extras(net):
    saved=net.state_dict()
    return {k:v for k,v in net.named_buffers()if k not in saved}


@torch.no_grad()
def unpack(doc):
    assert doc["format"]==FORMAT and doc["seed"]in (1,2,3)
    lex=Alphabet(doc["alphabet"],doc["legal"])
    net=build(doc["fixed"]["relay.book"].clone())
    net.load_state_dict(doc["parameters"],strict=True)
    other=extras(net)
    assert other.keys()==doc["fixed"].keys()
    for k,v in other.items():
        value=doc["fixed"][k]
        assert value.shape==v.shape and value.dtype==v.dtype
        v.copy_(value)
    surface=Surface(net.writer.embedding.weight,lex.ids,False)
    for label in ("key","body","book"):assert torch.equal(getattr(surface,label),doc["surface"][label])
    assert torch.equal(surface.book,net.relay.book)
    assert net.writer.goal.method=="both"and net.writer.goal.speed=="slow"
    return net,lex,surface


def load(path,reference):
    return unpack(verified(path,reference,256*2**20))


class Single(Pulse):
    """One stream without left padding. Same scheduling as the batch language probe."""
    def __init__(self,model):
        self.depth=12
        self.net=model
        self.init=model.initial(1)
        self.layout=[tuple(t.size(1)for t in b)for b in self.init]
        self.buf=pack(self.init)
        assert self.buf.shape==(1,VALUES[0])
        self.current=torch.zeros(1,1,640)
        self.v=torch.zeros(1,640)
        self.x=torch.zeros((1,1),dtype=torch.long)
        self.graph=None
        self.ticks=0

    def advance(self,lists,state=None):
        one,=lists
        assert 0< len(one) and all(0<=k<4096 for k in one)
        self.buf.copy_(pack(self.init)if state is None else state)
        for k in one:
            assert k!=0 or state is None
            self.x.fill_(k)
            data=self.one()
            self.buf.copy_(data[:,4096:])
            self.ticks+=1
        return data[:,:4096].clone(),self.buf.clone()


@torch.no_grad()
def speaker(loaded,batch=False):
    net,lex,surface=loaded
    if batch:
        net=net.to("cuda")
        with routed(net,"slow"):
            return Talk(BatchTalk(net,lex,surface,"focus",12),"both")
    return Talk(SimpleNamespace(net=net,lex=lex,surface=surface,arm="focus",
                            allowed=torch.tensor(lex.legal,dtype=torch.bool),clock=Single(net.writer)),"both")


@torch.no_grad()
def advance(t,line,state=None,limit=128):
    if len(line)>2048:raise ValueError("experimental turn limit")
    t.surface.parse(line)
    with routed(t.net,"slow"):
        response,after=t.say([line],state,limit=limit)
    valid(after)
    return response,after


def valid(state):
    assert len(state)==3
    for x,shape in zip(state,((1,VALUES[0]),(1,64,256),(1,224)),strict=True):
        if x.shape!=shape or x.dtype!=torch.float32 or not x.isfinite().all():
            raise ValueError("invalid recurrent state")
    assert state[1].abs().max()<=1.00001


def snapshot(path,reference,t,state):
    valid(state)
    assert path.resolve()==path and re.fullmatch("[0-9a-f]{64}",reference)
    block=dict(model=reference,format=FORMAT,ticks=t.clock.ticks,state=tuple(x.detach().clone().contiguous()for x in state))
    with path.open("xb")as f:torch.save(block,f)
    return digest(path.read_bytes())


def resume(path,proof,reference,t):
    doc=verified(path,proof,512*1024)
    if doc["format"]!=FORMAT or doc["model"]!=reference:raise ValueError("different model")
    assert set(doc)=={"model","format","ticks","state"}and type(doc["ticks"])is int and doc["ticks"]>=0
    valid(doc["state"])
    t.clock.ticks=doc["ticks"]
    return doc["state"]
