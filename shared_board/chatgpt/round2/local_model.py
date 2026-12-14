"""Offline inference. No lesson file, scorer, transcript, network or desktop access."""
from pathlib import Path
import io
import hashlib
import json
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parent))
from companion import State,Session,Companion
from lessons import WORK,Q,A,W,ALPHABET,Codec,words
from paper import step

FOLDER = WORK/"preview"
FORMAT = 1


class Vocabulary:
    lex_feedback = Codec.lex_feedback

    def __init__(self,inp,lex):
        self.inp = dict(inp)
        self.lex = list(lex)
        self.out = {w:i for i,w in enumerate(lex)}


def fingerprint(net,c):
    h = hashlib.sha256()
    settings = (FORMAT,Q,A,W,ALPHABET,c.inp,c.lex,net.arm,net.edit.selection,net.edit.location,net.edit.commit)
    h.update(json.dumps(settings,sort_keys=True).encode())
    for k,v in sorted(net.state_dict().items()):
        h.update(repr((k,str(v.dtype),tuple(v.shape))).encode())
        h.update(v.detach().contiguous().cpu().reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def load_one(file):
    bundle = torch.load(file,map_location="cpu",weights_only=True)
    assert bundle["format"]==FORMAT
    name = bundle["name"]
    assert name in ("C1","C2","C3","G1","G2","G3")
    codec = Vocabulary(bundle["inp"],bundle["lex"])
    net = Companion(name[0],codec,int(name[1]))
    net.load_state_dict(bundle["model"],strict=True)
    assert fingerprint(net,codec)==bundle["fingerprint"]
    return net.eval(),codec,bundle["fingerprint"]


class Device:
    """The clock and words are external. No previously generated reply is supplied."""
    def __init__(self,net,codec,identity):
        self.network = Session(net,codec)
        self.id = identity
        self.new()

    @classmethod
    def open(cls,file):
        return cls(*load_one(file))

    def new(self):
        self.state = self.network.net.start(1)

    @torch.inference_mode()
    def hear(self,text,display=None):
        tokens = words(text)
        if not text.isascii() or "_" in text:
            raise ValueError("This model reads English letters, digits and basic punctuation only.")
        if not 1<=len(tokens)<=Q or any(len(w)>W for w in tokens):
            raise ValueError("Use 1–16 words and punctuation marks, with up to 16 characters each.")
        turn,_ = self.network.observe([text],self.state,frame=display)
        result,info = self.network.generate(turn)
        self.state = turn.state
        return result[0],bool(info["finished"][0])

    @torch.inference_mode()
    def tick(self,position,display=None):
        move,v,contact,self.state = self.network.advance(position,self.state,display)
        return step(position,move,v),contact>0

    def snapshot(self):
        buf = io.BytesIO()
        # Clone to avoid also saving storage belonging to other tensors.
        fields = {k:v.detach().cpu().contiguous().clone() for k,v in self.state._asdict().items()}
        torch.save(dict(identity=self.id,format=FORMAT,state=fields),buf)
        return buf.getvalue()

    def restore(self,data):
        saved = torch.load(io.BytesIO(data),map_location="cpu",weights_only=True)
        if saved["identity"]!=self.id or saved["format"]!=FORMAT:
            raise ValueError("This memory belongs to different weights.")
        values = saved["state"]
        empty = self.network.net.start(1)
        if set(values)!=set(empty._fields):
            raise ValueError("Incomplete state.")
        for k,v in empty._asdict().items():
            x = values[k]
            if x.dtype!=v.dtype or x.shape!=v.shape or not x.isfinite().all():
                raise ValueError("Invalid state.")
        if not 0<=values["pulse"].item()<empty.program.shape[1]:
            raise ValueError("Invalid position in movement program.")
        self.state = State(**values)
