"""DW1. Lossless units and a common stream of adjacent practice conversations."""
from pathlib import Path
import functools
import hashlib
import re
import sys
import random
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import world_pictures as world

Q,A = 24,25
V,STOP,OTHER = 227,1,2
BLANK = "\n"
PAIR = 2*world.PRACTICE_TURNS[1]+1
POOL = 49152
BATCH = 16
DICT_SEED = world.PRACTICE_FROM+297
BANK_SEED = world.PRACTICE_FROM+832071
STREAM_SEED = 846381
PATTERN = re.compile(r"[A-Za-z]+|.")
NAMES = tuple(k+s for s in "123" for k in "CG")


def source_id(s):
    return hashlib.blake2b(s,digest_size=16).hexdigest()


@functools.lru_cache(maxsize=1)
def alphabet():
    text = world.decode(world.reader(DICT_SEED,1200000))
    lines = re.findall(r"Q: ([^\n]+)\nA: ([^\n]+)\n",text)
    tok = sorted({item for row in lines for r in row for item in PATTERN.findall(r)})
    assert len(tok)==V-3
    return ("<pad>",BLANK,"<other>")+tuple(tok)


class Codec:
    def __init__(self,lex=None):
        self.lex = tuple(lex or alphabet())
        self.ids = {s:i for i,s in enumerate(self.lex)}
        assert len(self.lex)==len(self.ids)==V and self.lex[STOP]==BLANK
        self.hash = source_id(repr(self.lex).encode())

    def encode(self,s,out=False,known=True):
        if s==BLANK:
            assert not out
            return [STOP]
        t = PATTERN.findall(s)
        if "".join(t)!=s or not t or len(t)+int(out)>(A if out else Q):
            raise ValueError("One short line required")
        row = [self.ids.get(k,OTHER) for k in t]
        if known:
            assert OTHER not in row,s
        return row+([STOP] if out else [])

    def question(self,s,known=True):
        code = self.encode(s,known=known)
        return code+[0]*(Q-len(code))

    def decode(self,ids):
        # No spacing or syntax code. Premature pad or unknown is literal.
        parts = []
        for i in ids:
            if i==STOP:
                return "".join(parts),True
            parts.append(self.lex[i])
        return "".join(parts),False


class Pool:
    def __init__(self,codec,seed,n=POOL):
        assert seed in (1,2,3)
        self.seed = seed
        self.buf = np.zeros((n,PAIR,Q+A),np.uint8)
        self.live = 0
        gen = random.Random(BANK_SEED+seed)
        low,high = world.PRACTICE_TURNS
        history = {}

        def lookup(q,a):
            key = q,a
            if key not in history:
                r = codec.question(q)
                y = codec.encode(a,True)
                assert codec.decode(y)==(a,True)
                history[key] = r+y+[0]*(A-len(y))
            return history[key]

        gap = [STOP]+[0]*(Q+A-1)
        for i in range(n):
            rows = []
            for half in range(2):
                length = low+int(gen.random()*(high-low+1))
                if half:
                    rows.append(gap)
                # No access to tags, known status or the internal world.
                example = world.Session(gen,length,practice=True).run()
                assert low<=len(example)==length<=high
                rows.extend(lookup(line[0],line[1]) for line in example)
            self.live += len(rows)-1
            self.buf[i,:len(rows)] = rows
        self.hash = source_id(memoryview(self.buf))

    def step(self,i,h,device):
        gen = np.random.default_rng([STREAM_SEED,self.seed,i])
        which = gen.integers(len(self.buf),size=BATCH)
        rows = self.buf[which]
        h.update(memoryview(rows))
        return torch.from_numpy(rows).to(device=device,dtype=torch.long)


def check():
    c = Codec()
    assert len(c.lex)==V
    reserved = {world.strokes(p) for p in world.HELD}
    for i in (1,2,3):
        x = Pool(c,i,n=200)
        a,b = [hashlib.blake2b() for _ in range(2)]
        assert torch.equal(x.step(88,a,"cpu"),x.step(88,b,"cpu")) and a.digest()==b.digest()
        count = 0
        for row in x.buf:
            assert (row[:,0]==STOP).sum()==1
            for turn in row:
                if turn[0] in (0,STOP):
                    assert not turn[1:].any()
                    continue
                q = "".join(c.lex[j] for j in turn[:Q] if j)
                r,end = c.decode(turn[Q:])
                assert end and not world.novel(q) and not world.novel(r) and r not in reserved
                assert c.question(q)==turn[:Q].tolist()
                count += 1
        assert count==x.live
        print(i,x.hash,count,flush=True)
    print("Practice vocabulary",len(c.lex),c.hash)


if __name__=="__main__":
    check()
