"""R3LINK. Local conversation and actual movement in a single session.

Character scheduling follows memory_session. The observer gets a copy
of the actions after the choice. It has no way to write an answer.
"""
import os
from pathlib import Path
import sys

import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from memory_session import (Session,DEFAULT,TAGS,weights,Player,ARCHIVE,ALPHABET,check_value,
                            digest,checksum,prompt,standard,MAGIC)
from link_state import factory,hand_view,SIDE
from link_cell import CODE
from ink_fit import modelsum


def bounds(i,v):
    if i in (9,10):
        if v.min()<0 or v.max()>7:
            raise ValueError("Invalid address.")
    elif i==20:
        if not torch.isfinite(v).all() or v.abs().max()>1.0001:
            raise ValueError("Invalid association.")
    elif i==24:
        if v.min()<0 or v.max()>=SIDE:
            raise ValueError("Invalid cursor.")
    elif i==25:
        if v.abs().max()>1:
            raise ValueError("Invalid movement.")
    else:
        check_value(i,v)


def identities(model):
    return dict(ear=checksum(model.ear),selector=checksum(model.router),
                spelling=checksum(model.bridge),cross=checksum(model.cross),hand=modelsum(model.stylus))


class Board(Session):
    @torch.inference_mode()
    def __init__(self,tag=DEFAULT,batch=1,dev="cpu",source=None,build=factory):
        if tag not in TAGS or not 1<=batch<=128:
            raise ValueError("Unknown circuit or session size.")
        self.tag,self.batch,self.layer,self.dev=tag,batch,CODE,dev
        if source is None:
            source=weights(int(tag[1]),Path(os.environ.get(
                "CIRCUIT_NETS",Path.home()/"Downloads/v1_run3_nets.tar")))
        self.model=build(tag,dev,source)
        self.stream=Player(self.model,batch)
        self.parts=identities(self.model)
        checks=[ARCHIVE,tag,str(batch),self.layer,*self.parts.values()]
        self.identity=digest(".".join(checks).encode())
        self.clear()
        self.size=sum(x.nbytes for x in self.state)

    @torch.inference_mode()
    def begin(self,cursor):
        if (cursor.shape!=(self.batch,2) or cursor.min()<0 or cursor.max()>=SIDE or
                cursor.dtype!=torch.long):
            raise ValueError("Invalid initial cursor.")
        self.clear()
        hand_view(self.state).xy.copy_(cursor)

    @torch.inference_mode()
    def restore(self, data):
        marker = len(MAGIC)
        if (len(data) != marker + 32 + self.size or data[:marker] != MAGIC
                or data[marker:marker+16] != self.identity):
            raise ValueError("This state is incompatible with the current circuit.")
        if digest(self.identity + data[marker+32:]) != data[marker+16:marker+32]:
            raise ValueError("The saved state has changed or is damaged.")
        recovered = []
        payload = bytearray(data[marker+32:])
        offset = 0
        for i, ref in enumerate(self.state):
            block = payload[offset:offset+ref.nbytes]
            if ref.dtype == torch.bool and max(block) > 1:
                raise ValueError("Invalid bit.")
            t = torch.frombuffer(block, dtype=ref.dtype).view_as(ref)
            bounds(i, t)
            recovered.append(t)
            offset += ref.nbytes
        assert offset == self.size
        for dest, t in zip(self.state, recovered, strict=True):
            dest.copy_(t)

    @torch.inference_mode()
    def show(self, lines, cards=None):
        if len(lines) != self.batch:
            raise ValueError("Expected one message per user.")
        n = self.batch
        lines = [standard(q) for q in lines]
        if cards is not None:
            if (cards.shape!=(n,3,3,SIDE,SIDE) or cards.device.type!=self.dev or
                    not torch.isfinite(cards).all() or cards.min()<0 or cards.max()>1):
                raise ValueError("Expected three colour cards per session.")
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
