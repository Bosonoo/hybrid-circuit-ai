"""BOOKSTAND. One immutable numerical policy. No file lookup during a tick.

Calibration, fixed typewriter geometry, alphabet, masks and auxiliary
training objectives retain their constraints. No operating system adapter.
"""
from pathlib import Path
from hashlib import sha256
from types import SimpleNamespace
import sys
import json
import numpy as np
import torch
from tokenizers import Tokenizer
sys.path.insert(0,str(Path(__file__).resolve().parent))
from book_cell import make
from refrain_cell import Refrain
from longview_cell import Longview
from scriptorium_cell import Writer as Author
from cuebook_memory import Readout
from cuebookr_cell import Current
from knotwork_cell import make as terms
from penrest_cell import make as onset
from keyway_cell import Writer as Hand
from galley_cell import GlyphPort
from linotyper_cell import Intake,Response
from linotype_cell import Companion,Pair,ink

ACTORS=("barebriefbase","onceballadlarge","bareequalres")


def sha(file):
    h=sha256()
    with file.open("rb")as src:
        for data in iter(lambda:src.read(1048576),b""):h.update(data)
    return h.hexdigest()


def unpacked(policy):
    return dict(author=policy.clock.net,reader=policy.readout.reader,timing=policy.readout.current,
                intake=policy.sensor.control)


def encode(policy,pair,alphabet,actor,seed):
    assert actor in ACTORS and seed in (1,2,3)
    source=policy.sensor.source
    words=sorted(source.bank,key=source.bank.get)
    assert list(map(source.bank.get,words))==list(range(131))
    header=dict(actor=actor,seed=seed,words=words,revision=1)
    assert policy.readout.mode=="selected" and policy.hand.clock is False
    assert np.array_equal(policy.hand.w,source.old)
    values={"metadata":np.frombuffer(json.dumps(header,sort_keys=True).encode(),np.uint8),
            "alphabet":np.frombuffer(alphabet,np.uint8),"legal":policy.mask.numpy(),
            "eye":source.old,"calibration":pair.template,"examples":pair.count}
    for name,layer in unpacked(policy).items():
        for k,t in layer.state_dict().items():
            values[name+"_"+k]=t.detach().cpu().numpy()
    for k,t in policy.hand.p.items():values["motor_"+k]=t
    assert all(isinstance(v,np.ndarray) and v.dtype.kind in "biuf" for v in values.values())
    return values


def signatures(values):
    seals={}
    for k,v in sorted(values.items()):
        x=sha256(repr((v.shape,v.dtype.str)).encode())
        x.update(v if v.flags.c_contiguous else v.tobytes())
        seals[k]=x.hexdigest()
    return seals


def count(policy):
    n={k:sum(t.numel()for t in layer.parameters())for k,layer in unpacked(policy).items()}
    n.update(motor=sum(x.size for x in policy.hand.p.values()),eye=policy.hand.w.size,
             mixture=policy.readout.reader.mixtures.numel())
    return n


def restore(file,expected):
    # This file is a locally built archive. Never load object arrays.
    if sha(file)!=expected:raise ValueError("wrong policy checksum")
    with np.load(file,allow_pickle=False)as z:
        assert len(z.files)==len(set(z.files))
        values=dict(z)
    def tensor(k):return torch.from_numpy(values[k])
    hdr=json.loads(values["metadata"].tobytes())
    a,i=hdr["actor"],hdr["seed"]
    assert a in ACTORS and i in (1,2,3) and hdr["revision"]==1
    kind="gru"if a=="bareequalres"else"rc"
    if a=="onceballadlarge":core=Refrain("large",False,1)
    else:core=make("rail"if kind=="rc"else"resgru","small",False)
    net=Author(Longview(core,"fade",False),"open",False)
    table=values["reader_table"].transpose(1,2,0)
    reader=Readout(dict(bare=table[0],inline=table[1]),terms(i,"recent",131),tensor("reader_mixtures"))
    timing=Current(tensor("timing_columns"))
    control=onset(i,kind)
    def install(label,layer):
        state={k[len(label)+1:]:torch.from_numpy(v)for k,v in values.items()if k.startswith(label+"_")}
        layer.load_state_dict(state,strict=True)
        layer.eval().requires_grad_(False)
    for label,layer in (("author",net),("reader",reader),("timing",timing),("intake",control)):
        install(label,layer)
    alphabet=values["alphabet"].tobytes()
    tok=Tokenizer.from_buffer(alphabet)
    view=ink.Sensors(values["eye"],hdr["words"],tok)
    pen=Hand.__new__(Hand)
    pen.p={k[6:]:v for k,v in values.items()if k.startswith("motor_")}
    pen.w=view.old
    pen.kind=kind
    pen.clock=False
    pair=Pair(values["calibration"],values["examples"])
    port=GlyphPort(SimpleNamespace(read_bytes=lambda:alphabet))
    live=Companion(net,Response(reader,timing,"selected"),Intake(view,control),port,pen,tensor("legal"))
    assert signatures(encode(live,pair,alphabet,a,i))==signatures(values)
    return live,pair,a,i
