"""R3TL. One CPU pulse and a reproducible teaching display."""
import hashlib
from pathlib import Path
import random
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from trail import Packet,Pulse,create,think,checksum
from exchange_world import render
from gesture_world import words
from visual_circuit import Live,Display,TAG,snapshot_files

MAGIC=b"R3T1"
MODELS=tuple(a+"PE"+s for s in "123" for a in "CG")


class Current:
    @torch.inference_mode()
    def __init__(self,tag=TAG,net=None):
        if tag not in MODELS:
            raise ValueError("Unknown model")
        self.tag=tag
        self.net=net if net is not None else create(tag,"cpu")
        self.identity=checksum(self.net)
        self.clear()

    @torch.inference_mode()
    def clear(self):
        self.state=self.net.initial(1)

    @torch.inference_mode()
    def hear(self,line,frame):
        if (frame.shape!=(15,45,3) or frame.dtype!=torch.float32 or not torch.isfinite(frame).all()
            or frame.min()<0 or frame.max()>1):
            raise ValueError("This display expects a row of three RGB patches.")
        tail,tokens=[torch.from_numpy(x)[None,None] for x in render(line)]
        self.state=self.net.observe(Packet(tail,tokens,frame[None,None]),self.state)

    @torch.inference_mode()
    def wait(self,n=1):
        if type(n) is not int or not 0<=n<=64:
            raise ValueError("Use 0 through 64 steps.")
        self.state=think(self.state,n)

    @torch.inference_mode()
    def out(self):
        return self.net.output(self.state)

    @torch.inference_mode()
    def answer(self):
        x=self.out()
        point,name,drawing=[v[0].argmax(-1) for v in x]
        return int(point),words(name.tolist()),tuple(drawing.tolist())

    def values(self):
        return (*self.state.sensory,*self.state[1:])

    @torch.inference_mode()
    def view(self,names):
        # Diagnostic read-only lookup. Project the ACTUAL pulse and directed
        # weights on all the displayed words. No access to the task graph.
        ids=torch.tensor([render(k)[1][0].tolist() for k in names])
        x=self.net.terminals(ids[None])[0]
        charge=(x @ self.state.charge[0,:,:,None]).squeeze(-1).mean(0)
        flow=(x @ self.state.conductance[0] @ x.transpose(-2,-1)).mean(0)
        return charge,flow

    def size(self):
        return 36+sum(v.numel()*4 for v in self.values())

    def record(self):
        raw=b"".join(v.detach().cpu().numpy().astype("<f4",copy=False).tobytes() for v in self.values())
        data=MAGIC+bytes.fromhex(self.identity)+raw
        return data+hashlib.blake2b(data,digest_size=16).digest()

    @torch.inference_mode()
    def restore(self,data):
        if (len(data)!=self.size() or not data.startswith(MAGIC+bytes.fromhex(self.identity))
            or data[-16:]!=hashlib.blake2b(data[:-16],digest_size=16).digest()):
            raise ValueError("Snapshot damaged or made with another model.")
        flat=torch.from_numpy(np.frombuffer(data[20:-16],dtype="<f4").copy())
        if not torch.isfinite(flat).all() or flat.abs().max()>1.0001:
            raise ValueError("Invalid values.")
        sizes=self.values()
        items=[x.view_as(t) for x,t in zip(flat.split([v.numel() for v in sizes]),sizes,strict=True)]
        check=Pulse(Live(*items[:-4]),*items[-4:])
        if (check.conductance.min()<0 or check.conductance.sum(-1).max()>1.0001
            or check.rate.min()<0 or check.charge.min()<0 or check.charge.sum(-1).max()>1.0001):
            raise ValueError("Invalid conductances.")
        self.state=check

    def local(self,index,writing):
        if type(index) is not int or index not in range(1,9):
            raise ValueError("Unknown deck")
        p,tmp=snapshot_files("pulse",self.tag+"_"+str(index))
        f=p.with_suffix(".state")
        if tmp.is_symlink() or f.is_symlink():
            raise ValueError("A regular file is required.")
        if writing:
            tmp.write_bytes(self.record())
            tmp.replace(f)
        else:
            with f.open("rb") as reader:
                self.restore(reader.read(self.size()+1))


class Stage:
    """The curriculum and the display belong to the outside world.

    All facts are given as separate text lines, the marked demonstrations
    as ordinary RGB inputs. Names include the full reserved alphabet.
    """
    def __init__(self,seed):
        self.seed=seed
        self.screen=Display(seed)
        r=random.Random(seed+7153)
        self.names=r.sample(self.screen.options,16)
        targets=range(3)
        self.lectures=[("this is "+self.names[j]+".",self.screen.layout(j)) for j in r.sample(targets,3)]
        self.screen.shuffle()
        self.image=self.screen.layout()
        shared=[(i,i+1) for i in (3,4,5,6,8,9,11,12)]+[(10,0),(13,1),(14,15),(15,14)]
        r.shuffle(shared)
        self.initial=[self.line(7,2)]+[self.line(i,j) for i,j in shared]
        self.direction=r.randrange(2)
        self.route=[self.line(7,j) for j in (8,11)]
        self.source="follow "+self.names[3]+"."
        self.loop="follow "+self.names[14]+"."

    def line(self,a,b):
        return self.names[a]+" leads to "+self.names[b]+"."

    def introduce(self,net):
        for line,image in self.lectures:
            net.hear(line,image)
        for text in self.initial:
            net.hear(text,self.image)
        net.hear(self.route[self.direction],self.image)

    def redirect(self,net):
        net.hear(self.route[1-self.direction],self.image)

    def request(self,net,blank=False):
        net.hear(self.source,torch.zeros_like(self.image) if blank else self.image)
