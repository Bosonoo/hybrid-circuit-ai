"""R3W. One interaction with the frozen R3BR visual circuit on a CPU."""
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from exchange import State, Packet
from adjacent import Live
from exchange_rails import create
from exchange_world import render
from gesture_world import words
from gesture_train import checksum
from visual_circuit import TAG, Display, snapshot_files

PREFIX = b"R3W1"
ACTIONS = {
    "teach": "this is {}.",
    "find": "where is {}?",
    "reverse": "name this.",
    "draw": "draw {}.",
    "commit": "swap {} and {}.",
    "imagine": "imagine swapping {} and {}.",
    "keep": "keep {} and {}.",
    "possible": "in that case, find {}.",
}


def speak(net, kind, rgb, left="", right=""):
    """User controls construct the input only. Never provide the action ID."""
    line = ACTIONS[kind].format(left,right)
    frame = torch.zeros_like(rgb) if kind=="draw" else rgb
    return line, net.step(line,frame)


class Thought:
    @torch.inference_mode()
    def __init__(self, tag=TAG, network=None):
        self.tag = tag
        self.network = network if network is not None else create(tag,"cpu")
        self.identity = checksum(self.network)
        self.clear()

    @torch.inference_mode()
    def clear(self):
        self.state = self.network.initial(1)

    def values(self):
        return (*self.state.body,self.state.preview)

    @torch.inference_mode()
    def step(self, line, rgb):
        if rgb.shape != (15,45,3) or rgb.dtype!=torch.float32 or not torch.isfinite(rgb).all():
            raise ValueError("Expected three adjacent RGB patches.")
        tail, text = [torch.from_numpy(v)[None,None] for v in render(line)]
        answer, self.state = self.network(Packet(tail,text,rgb[None,None]), self.state)
        point, name, stroke = [head[0,0].argmax(-1) for head in answer]
        return int(point),words(name.tolist()),tuple(stroke.tolist())

    def record(self):
        # Fixed-size little-endian values only. No pickle, UI, displayed
        # cards, action list, target mapping, prior outputs or transcript.
        raw = b"".join(v.detach().numpy().astype("<f4",copy=False).tobytes()
                       for v in self.values())
        body = PREFIX + bytes.fromhex(self.identity) + raw
        return body+hashlib.blake2b(body,digest_size=16).digest()

    def size(self):
        return 36+4*sum(v.numel() for v in self.values())

    @torch.inference_mode()
    def restore(self, data):
        if (len(data)!=self.size() or not data.startswith(PREFIX+bytes.fromhex(self.identity))
            or hashlib.blake2b(data[:-16],digest_size=16).digest()!=data[-16:]):
            raise ValueError("This snapshot is incomplete or belongs to another model.")
        v = torch.from_numpy(np.frombuffer(data[20:-16],dtype="<f4").copy())
        if not torch.isfinite(v).all() or v.abs().max()>1.0001:
            raise ValueError("Invalid voltages.")
        refs = self.values()
        pieces = [s.view_as(t) for s,t in zip(v.split([x.numel() for x in refs]),refs,strict=True)]
        self.state = State(Live(*pieces[:-1]),pieces[-1])

    def local(self, deal, writing):
        if type(deal) is not int or deal not in range(1,9):
            raise ValueError("Unknown deck.")
        f,t = snapshot_files("whatif",self.tag+"_"+str(deal))
        path = f.with_suffix(".state")
        if path.is_symlink() or t.is_symlink():
            raise ValueError("Regular files only.")
        if writing:
            raw = self.record()
            with t.open("wb") as out:
                out.write(raw)
            t.replace(path)
        else:
            with path.open("rb") as inp:
                raw = inp.read(self.size()+1)
            self.restore(raw)
