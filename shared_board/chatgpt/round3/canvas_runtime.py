"""R3CANVAS. All observations refer to actions already taken by the model."""
from pathlib import Path
import os
import sys

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from canvas_cell import (factory,tip,CODE,SIDE,INK,VOICE,AIM,FIND,HAND,LESSON,
                         load_lesson,checksum,modelsum)
from memory_session import (Session,DEFAULT,TAGS,weights,Player,ARCHIVE,ALPHABET,check_value,
                            digest,prompt,standard)
from spelling_train import digest as numeric

MAGIC=b"HCA.CANVAS.1\n"


def validate(i,value):
    t=value
    if t.dtype==torch.bool:
        return
    if i in (9,10):
        if t.min()<0 or t.max()>7:
            raise ValueError("Invalid context.")
    elif i in (AIM,HAND+3,HAND+7):
        if t.min()<0 or t.max()>=SIDE:
            raise ValueError("Invalid position.")
    elif i==HAND+4:
        if t.min()<-1 or t.max()>1:
            raise ValueError("Invalid direction.")
    elif i==19:
        if not torch.isfinite(t).all() or t.abs().max()>1.0001:
            raise ValueError("Invalid key.")
    elif i==HAND+8:
        if not torch.isfinite(t).all() or t.abs().max()>200.:
            raise ValueError("Invalid learned weights.")
    elif i==INK:
        check_value(i,t)
        if t[:,:,:756].view(len(t),6,14,54).sum(-1).max()>1.0001:
            raise ValueError("Multiple charges.")
    else:
        check_value(i,t)


def identity(m):
    return dict(ear=checksum(m.ear),selector=checksum(m.router),spelling=checksum(m.bridge),
                sight=checksum(m.sight),hand=modelsum(m.stylus),
                whitening=numeric(m.white),basis=numeric(m.basis))


class Studio(Session):
    @torch.inference_mode()
    def __init__(self,tag=DEFAULT,batch=1,dev="cpu",kind="U",settle="normal",
                 source=None,lesson=load_lesson,make=factory,series=CODE):
        if tag not in TAGS or kind not in ("U","A") or not 1<=batch<=128:
            raise ValueError("Unknown circuit or session size.")
        self.tag,self.batch,self.layer,self.dev=tag,batch,series+"-"+kind,dev
        if source is None:
            source=weights(int(tag[1]),Path(os.environ.get(
                "CIRCUIT_NETS",Path.home()/"Downloads/v1_run3_nets.tar")))
        self.model=make(tag,dev,batch,source,kind,settle,lesson)
        self.stream=Player(self.model,batch)
        self.parts=identity(self.model)
        checks=[ARCHIVE,tag,str(batch),self.layer,*self.parts.values()]
        self.identity=digest(".".join(checks).encode())
        self.clear()
        self.size=sum(x.nbytes for x in self.all_numeric())

    def all_numeric(self):
        return (*self.state,self.model.weight)

    @torch.inference_mode()
    def begin(self,position=None):
        self.clear()
        if position is not None:
            if (position.shape!=(self.batch,2) or position.min()<0 or
                    position.max()>=SIDE or position.dtype!=torch.long):
                raise ValueError("Invalid cursor.")
            tip(self.state).position.copy_(position)

    @torch.inference_mode()
    def clear(self):
        self.stream.reset()
        self.model.weight.zero_()

    @torch.inference_mode()
    def night(self):
        receipt=self.model.sleep(self.state)
        self.stream.reset()
        return receipt

    @torch.inference_mode()
    def dump(self):
        payload=b"".join(x.cpu().contiguous().numpy().tobytes() for x in self.all_numeric())
        assert len(payload)==self.size
        return MAGIC+self.identity+digest(self.identity+payload)+payload

    @torch.inference_mode()
    def restore(self,data):
        start=len(MAGIC)
        body=data[start+32:]
        if (len(body)!=self.size or not data.startswith(MAGIC+self.identity)
                or digest(self.identity+body)!=data[start+16:start+32]):
            raise ValueError("Incompatible or damaged state.")
        current=self.all_numeric()
        data=bytearray(body)
        recovered=[]
        offset=0
        for i,ref in enumerate(current):
            block=data[offset:offset+ref.nbytes]
            if ref.dtype==torch.bool and max(block)>1:
                raise ValueError("Invalid bit.")
            t=torch.frombuffer(block,dtype=ref.dtype).view_as(ref)
            validate(i,t)
            recovered.append(t)
            offset+=ref.nbytes
        assert offset==len(body)
        for dest,t in zip(current,recovered,strict=True):
            dest.copy_(t)

    @torch.inference_mode()
    def show(self, lines, cards=None):
        if len(lines) != self.batch:
            raise ValueError("Expected one message per user.")
        n = self.batch
        lines = [standard(q) for q in lines]
        if cards is not None:
            if (cards.dtype!=torch.float32 or cards.shape!=(n,2,SIDE,SIDE) or cards.device.type!=self.dev or
                    not torch.isfinite(cards).all() or cards.min()<0 or cards.max()>1):
                raise ValueError("Expected red and ink sensor planes.")
        received, address, signals = self.model.observe(
            self.state, torch.arange(n, device=self.dev), lines, cards)
        pending = [prompt(q)[::-1] for q in received]
        code = torch.zeros(n, dtype=torch.long)
        caps = [False] * n
        answers = [""] * n
        running = set(range(n))
        # Preserve the exact state at each emitted newline. The other
        # lanes can be longer. Any dummy ticks in a completed lane are
        # isolated and reversed, including the in-place mutable links.
        suspended = []
        while running:
            closing = []
            for i in running:
                if pending[i]:
                    code[i] = pending[i].pop()
                elif code[i].item() == 0:
                    closing.append(i)
            choice = self.stream(code).cpu().tolist()
            running.difference_update(closing)
            if closing and running:
                ids = torch.tensor(closing, device=self.dev)
                suspended.append((ids, tuple(v.index_select(0, ids) for v in self.state)))
            for i in running:
                if pending[i]:
                    continue
                c = choice[i]
                if c == 0 or len(answers[i]) == 95:
                    caps[i] = c != 0
                    code[i] = 0
                else:
                    answers[i] += ALPHABET[c]
                    code[i] = c
        for ids, snap in suspended:
            for dest, saved in zip(self.state, snap, strict=True):
                dest.index_copy_(0, ids, saved)
        return answers, caps, received, address, signals

    def respond(self,lines):
        return self.show(lines)[:3]
