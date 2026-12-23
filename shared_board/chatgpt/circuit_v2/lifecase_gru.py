"""LIFECASE GRU motor comparison. Fixed constructors, numeric checkpoint, no stored objects or dynamic imports.

This packages the marked desktop prototype. Its rendering and ground truth
are intentionally absent. No process input or keyboard/mouse APIs.
"""
from pathlib import Path
from hashlib import sha256
from zipfile import ZipFile
import json
import sys
import re
import numpy as np
import torch
from tokenizers import Tokenizer
sys.path.insert(0,str(Path(__file__).resolve().parent))

from book_cell import make
from refrain_cell import Refrain
from longview_cell import Longview
from scriptorium_cell import Writer
from book_reply import Reader
from ribbon_port import SheetAlphabet
from inset_cell import Pins
from marginalia_cell import Select
from turnpage_cell import Return
from polarity_cell import Polarity
from duplex_cell import Filter
from flyleafr_cell import Charge
from sourcebook_cell import Cell
from paperkeyr_build import Reader as Page
from paperkey_cell import Echo
from liveink_cell import SelfEcho
from writewayr_cell import Current
from patchcord_cell import Desk
from flydesk_run import Hand
from keepwatch_cell import Contact
from samewindow_cell import Visitor
from samewindowr_cell import Visitor as Check
from airlock_cell import Visitor as New

ALPHABET="c195c05fc4e8e3008ec03a84c667368a20be9ebbe4385627f11608446ee903d8"
FAMILIES=("barebriefbase","onceballadlarge","bareequalres")
MAX=300*2**20


def check(ok,message):
    if not ok:raise ValueError(message)


def checksum(p):
    h=sha256()
    with p.open("rb")as f:
        for b in iter(lambda:f.read(1024*1024),b""):h.update(b)
    return h.hexdigest()


def body(a):
    check(a in FAMILIES,"family")
    if a=="onceballadlarge":
        root=Refrain("large",False,1)
    else:
        root=make("rail" if a=="barebriefbase" else "resgru","small",False)
    return Writer(Longview(root,"fade",False),"open",False)


def flat(v):
    if torch.is_tensor(v):v=v.detach().cpu().numpy()
    x=np.asarray(v)
    check(x.dtype.kind in "uibf" and x.nbytes<=MAX and np.isfinite(x).all(),"data")
    return x


def code(x):
    return sha256(x.tobytes()).hexdigest()


def fingerprint(values):
    return sha256(json.dumps([[k,str(x.dtype),list(x.shape),code(x)]
        for k,x in sorted(values.items())],separators=(",",":")).encode()).hexdigest()


def gather(hand,brake,a,alphabet):
    d=hand.desk
    assert type(d)is Desk and type(hand)is Hand and type(d.net)is SelfEcho
    assert d.slow is d.net.slow and d.net.writer.port is d.port and d.port is hand.port
    author=d.net.writer
    net=author.reader.net
    field=author.field.currents.__self__
    assert all(v.__self__ is field for v in vars(author.field).values())
    assert type(field)is Filter and type(d.word)is Filter
    assert type(net)is Writer and net.study=="open"
    assert a in FAMILIES and d.seed in (1,2,3)
    assert d.slow.mode=="joint" and d.wire.kind=="actual" and author.polarity.kind=="ordered"
    assert not d.deny and not d.clock and hand.enabled and d.mode=="own"
    assert d.permitted and not d.blind and not d.compare
    assert d.seed==hand.seed==author.reader.seed and brake.kind=="rc"
    assert d.horizon==48 and set(d.cost_fit)=={"joint"}
    assert d.kind in ("rc","gru") and d.stale.mode=="ordered"
    assert d.slow.kind in ("circuit","gru")
    assert field.kind==d.word.kind and d.word.kind in ("local","gru")
    assert sha256(alphabet).hexdigest()==ALPHABET
    meta=dict(version=1,seed=int(d.seed),family=a,motor=d.kind,word=d.word.kind,slow=d.slow.kind,
              together=field is d.word)
    data={"header":np.frombuffer(json.dumps(meta,sort_keys=True).encode(),dtype=np.uint8),
          "alphabet":np.frombuffer(alphabet,dtype=np.uint8)}
    for k,v in dict(optical=d.w,route=d.route_weights,gate=d.pins,tilt=d.slope,
                     current=d.current,stale=d.stale.w,bias=d.stale.bias,
                     mission=d.mission,cost=d.cost_fit["joint"],scope=d.scope).items():
        data[k]=flat(v)
    expected={"cue.weight","field.weight","out.weight","out.bias"}
    if d.kind=="gru":
        expected.update("cell."+v+"_"+q for v in ("weight","bias") for q in ("ih","hh"))
    else:
        expected.update(("cell.weight","cell.bias"))
    assert set(d.p)==expected
    for name,v in d.p.items():
        assert re.fullmatch("[a-z_0-9]+[.](weight|bias)(_[ih]h)?",name)
        data["motor."+name]=flat(v)
    nets=dict(writer=net,wire=d.wire,polarity=author.polarity,words=d.word,
              opticalslow=d.slow,brake=brake)
    if not meta["together"]:nets["page"]=field
    for k,m in nets.items():
        assert not m.training
        for name,v in m.state_dict().items():data[k+"."+name]=flat(v)
    assert sum(x.nbytes for x in data.values())<MAX
    return data


def write(dest,data):
    with dest.open("xb")as f:np.savez(f,**data)
    return checksum(dest)


class Alphabet:
    def __init__(self,x):
        check(x.ndim==1 and x.dtype==np.uint8 and code(x)==ALPHABET,"wrong alphabet")
        self.raw=x.tobytes()

    def read_bytes(self):
        return self.raw


def tensors(p,mark):
    check(sys.flags.isolated and not sys.flags.optimize,"runtime")
    check(p.is_file() and not p.is_symlink() and 1<p.stat().st_size<MAX,"file")
    check(checksum(p)==mark,"digest")
    with ZipFile(p)as z:
        names=z.namelist()
        check(1<len(names)<4096 and len(names)==len(set(names)) and
              all(re.fullmatch("[A-Za-z0-9_.]+[.]npy",n) and ".." not in n for n in names),"inventory")
        check(all(v.compress_type==0 and v.file_size<=MAX for v in z.infolist())
              and sum(v.file_size for v in z.infolist())<=MAX,"size")
    with np.load(p,allow_pickle=False)as z:
        return {name:flat(z[name])for name in z.files}


def construct(values):
    meta=json.loads(values["header"].tobytes())
    assert meta["version"]==1 and meta["seed"]in (1,2,3)and meta["family"]in FAMILIES
    assert meta["word"]in ("local","gru")and meta["slow"]in ("circuit","gru")
    assert meta["motor"]in ("rc","gru")and type(meta["together"])is bool
    vocabulary=Alphabet(values["alphabet"])
    port=SheetAlphabet(vocabulary)
    def restore(module,name):
        parameters={k[len(name)+1:]:torch.from_numpy(x)
                      for k,x in values.items()if k.startswith(name+".")}
        assert set(parameters)==set(module.state_dict())
        for k,v in module.state_dict().items():
            check(parameters[k].dtype==v.dtype and parameters[k].shape==v.shape,"layout")
        module.load_state_dict(parameters,strict=True)
        return module.eval().requires_grad_(False)

    net=restore(body(meta["family"]),"writer")
    reader=Reader.__new__(Reader)
    reader.net=net
    reader.seed=meta["seed"]
    reader.device=torch.device("cpu")
    reader.codec=Tokenizer.from_str(vocabulary.read_bytes().decode("utf-8"))
    filt=restore(Filter(meta["word"]),"words")
    field=filt if meta["together"] else restore(Filter(meta["word"]),"page")
    pins=Pins(net.embedding.weight,port)
    vision=restore(Polarity("ordered"),"polarity")
    author=Select(reader,port,pins,Return(field),vision)
    # Bypass the historical training directory constructors. Rebind only
    # numeric members on the exact same implementation.
    d=Desk.__new__(Desk)
    d.w=values["optical"]
    d.p={k[6:]:v for k,v in values.items()if k.startswith("motor.")}
    d.kind=meta["motor"]
    d.clock=False
    d.proof={}
    d.horizon=48
    d.port=port
    d.seed=reader.seed
    d.route_weights=torch.from_numpy(values["route"])
    d.pins=values["gate"].tolist()
    d.slope=values["tilt"].tolist()
    d.current=values["current"].tolist()
    d.stale=Charge.__new__(Charge)
    d.stale.w=values["stale"]
    d.stale.bias=float(values["bias"].item())
    d.stale.mode="ordered"
    d.deny=False
    d.mode="own"
    d.word=filt
    d.mission=torch.from_numpy(values["mission"])
    d.compare=False
    d.slow=restore(Page(Cell(meta["slow"]),"joint",torch.empty_like(torch.from_numpy(
        values["opticalslow.page"]))),"opticalslow")
    d.cost_fit={"joint":torch.from_numpy(values["cost"])}
    d.scope=torch.from_numpy(values["scope"])
    d.permitted=True
    d.blind=False
    d.wire=restore(Current("actual"),"wire")
    d.net=Echo(author)
    d.net=SelfEcho(d)
    agent=Hand(d)
    brake=restore(Contact("rc"),"brake")
    after=gather(agent,brake,meta["family"],vocabulary.read_bytes())
    check(fingerprint(after)==fingerprint(values),"reconstruction")
    return agent,brake


def load(p,mark,variant="samewindow"):
    wrappers={"samewindow":Visitor,"samewindowr":Check,"airlock":New}
    check(variant in wrappers,"variant")
    with torch.no_grad():
        return wrappers[variant](*construct(tensors(p,mark)))
