"""B1. One live state and one set of parameters, including the day's statistics."""
from collections import namedtuple
import hashlib
import io
from pathlib import Path
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,HERE
from local_model import Device,Vocabulary,fingerprint,FORMAT
from contact_model import Mouse,MouseStream
from alias_model import Connected
from retina import Optic
from associations import Links
from activity import accumulate,Day,learn

TYPE = 2
NAMES = tuple(a+s for s in "123" for a in "CG")


class Continuous(namedtuple("Continuous",(*Connected._fields,"gram","coactivity"))):
    __slots__ = ()

    @property
    def optic(self):
        return Optic(self.image,self.positions,self.age,self.done)

    @property
    def links(self):
        return Links(self.metric,self.coupling)


class Circuit(Mouse):
    def start(self,n):
        state = super().start(n)
        _,b,k,_ = state.matrix.shape
        zero = state.matrix.new_zeros
        return Continuous(*state,zero(n,b,2*k,2*k),zero(n,b,2*k,k))

    def listen_once(self,q,state,rgb,fixed,command_fixed,ink_fixed,geometry=None,shuffle=None,
                    params=None,spatial_fixed=None):
        turn,eye = super().listen_once(q,state,rgb,fixed,command_fixed,ink_fixed,geometry,
                                       shuffle,params,spatial_fixed)
        a,b = accumulate(turn.key,turn.write,state.gram,state.coactivity)
        return turn._replace(state=Continuous(*turn.state,a,b)),eye

    @torch.no_grad()
    def sleep(self,state):
        # This event is defined for a single session. Multiple independent
        # owners must never be learned together into the same weight file.
        if not isinstance(state,Continuous) or len(state.matrix)!=1:
            raise ValueError("One uninterrupted session is required.")
        report = learn(self.slow,Day(state,state.gram[0],state.coactivity[0]),None)
        return self.start(1),report


def identity(net,c):
    h = hashlib.sha256()
    h.update(f"model version {TYPE}\n".encode("ascii"))
    h.update(fingerprint(net,c).encode("ascii"))
    return h.hexdigest()


def check_file(path):
    dest = Path(path).resolve()
    if not dest.is_relative_to(WORK.resolve()) or dest.is_relative_to(HERE.resolve()):
        raise ValueError("Keep all model files in the private model folder.")
    if dest.suffix!=".pt":
        raise ValueError("Use a model file ending in .pt")
    return dest


def encode(name,net,c):
    if name not in NAMES or net.arm!=name[0]:
        raise ValueError("Check model name.")
    return dict(format=TYPE,name=name,model=net.state_dict(),lex=c.lex,inp=c.inp,
                fingerprint=identity(net,c))


def unpack(obj,device="cpu"):
    if set(obj)!={"format","name","model","lex","inp","fingerprint"} or obj["format"]!=TYPE:
        raise ValueError("Unexpected package format.")
    name = obj["name"]
    if name not in NAMES:
        raise ValueError("Unknown model.")
    c = Vocabulary(obj["inp"],obj["lex"])
    net = Circuit(name[0],c,int(name[1]))
    net.load_state_dict(obj["model"],strict=True)
    if identity(net,c)!=obj["fingerprint"]:
        raise ValueError("The stored weights and vocabulary do not match.")
    if any(not torch.isfinite(v).all() for v in net.state_dict().values()):
        raise ValueError("Stored weights contain non-finite values.")
    return net.to(device).eval(),c,name,obj["fingerprint"]


def save_model(path,obj):
    # Existing packages are immutable. Write an independent version or
    # return an identical complete one. Save no session notes or tensors.
    dest = check_file(path)
    dest.parent.mkdir(parents=True,exist_ok=True)
    if not dest.exists():
        buf = io.BytesIO()
        torch.save(obj,buf)
        with dest.open("xb") as result:
            result.write(buf.getbuffer())
    fresh = torch.load(dest,map_location="cpu",weights_only=True)
    if (set(fresh)!=set(obj) or any(fresh[k]!=obj[k] for k in obj if k!="model")
            or set(fresh["model"])!=set(obj["model"])
            or any(not torch.equal(v.cpu(),fresh["model"][k]) for k,v in obj["model"].items())):
        raise FileExistsError("A different version exists at this location.")
    return obj["fingerprint"]


class Desk(Device):
    """Offline surface for the complete model. No transcript is an input."""
    def __init__(self,net,c,name,stamp):
        self.network = MouseStream(net,c)
        self.id,self.name = stamp,name
        self.new()

    @classmethod
    def open(cls,path):
        return cls(*unpack(torch.load(check_file(path),map_location="cpu",weights_only=True)))

    def restore(self,data):
        # A same-day pause is distinct from the weights-only sleep event.
        old = torch.load(io.BytesIO(data),map_location="cpu",weights_only=True)
        if old["identity"]!=self.id or old["format"]!=FORMAT:
            raise ValueError("Session came from a different model.")
        raw = old["state"]
        example = self.network.net.start(1)
        if set(raw)!=set(example._fields):
            raise ValueError("Incomplete session.")
        for key,v in example._asdict().items():
            a = raw[key]
            if a.dtype!=v.dtype or a.shape!=v.shape or not a.isfinite().all():
                raise ValueError("Invalid tensor.")
        if not 0<=raw["pulse"].item()<example.program.shape[1]:
            raise ValueError("Invalid movement position.")
        self.state = Continuous(**raw)

    @torch.inference_mode()
    def sleep_into(self,path):
        # If the private copy cannot be verified, preserve the current
        # session so that an I/O problem cannot silently lose the day.
        net = self.network.net
        before = net.slow.clone()
        try:
            start,report = net.sleep(self.state)
            obj = encode(self.name,net,self.network.c)
            sha = save_model(path,obj)
        except BaseException:
            net.slow.copy_(before)
            raise
        self.state,self.id = start,sha
        return report
