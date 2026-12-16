"""R3FR. Competition learned from last-word answers with a word-scale receptor."""
import argparse
import hashlib
import json
from pathlib import Path
import random
import sys

import torch
from torch import nn
from torch.nn import functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from feedback_data import INTRO, CHANGE, TRAIN, PEOPLE, ROLES
from route_train import encode, ABC, HOME
from word_competition import contest, assignments
from word_credit import unrelated
from gesture_model import Unit
from gesture_train import checksum, save, OUT

CODE = "R3FR"
STEPS, BATCH = 1000, 8
WIDTHS = {"C":56, "G":40}


def tokens(ids):
    """Up to sixteen alphabetic runs. Left-aligned letters, no vocabulary."""
    letters = (ids>=ABC["a"]) & (ids<=ABC["Z"])
    start = letters & ~F.pad(letters[:,:-1],(1,0),value=False)
    i = torch.arange(ids.shape[1],device=ids.device)
    pos = torch.where(start,i,len(i)).topk(16,largest=False,sorted=True).values
    jj = pos[...,None]+torch.arange(12,device=ids.device)
    keep = F.pad(letters,(0,12),value=False).gather(1,jj.flatten(1)).view_as(jj).int().cumprod(2)
    values = F.pad(ids,(0,12)).gather(1,jj.flatten(1)).view_as(jj)*keep
    return values


class Lexical(nn.Module):
    def __init__(self, family):
        super().__init__()
        w = WIDTHS[family]
        self.embed = nn.Embedding(65,8,padding_idx=0)
        self.word = Unit(family,96,w)
        self.output = nn.Linear(w,8)

    def forward(self, ids):
        code = tokens(ids)
        signal = self.word(self.embed(code).tanh().flatten(-2))
        v = self.output(signal)
        score = v[...,7].masked_fill(code[...,0]==0,-1.e4)
        return (score.softmax(-1)[...,None]*v[...,:7]).sum(1)


def lesson(r):
    values = r.sample(PEOPLE[:24],8)
    roles = r.sample(ROLES,6)
    edits = r.sample(range(6),2)
    given = [r.choice(INTRO).format(job,v) for job,v in zip(roles,values[:6],strict=True)]
    for i,j in enumerate(edits):
        values[j] = values[i+6]
        given.append(r.choice(CHANGE).format(roles[j],values[j]))
    for _ in range(6):
        given.insert(r.randrange(len(given)+1), unrelated(r))
    order = r.sample(range(6),6)
    asks = [r.choice(TRAIN).format(roles[j]) for j in order]
    return given,asks,[values[j] for j in order]


def batch(r, count, dev):
    lines, masks = [],[]
    for _ in range(count):
        given, asks, words = lesson(r)
        lines.extend(given+asks)
        tails = [s.rstrip(".?").split()[-1] for s in given]
        assert all(w in tails for w in words)
        masks.append([[tail==w for tail in tails] for w in words])
    return encode(lines,dev),torch.tensor(masks,device=dev,dtype=torch.float32),lines


def size(model):
    return sum(p.numel() for p in model.parameters())


def check(dev):
    samples = ["My dog's name is Rex.", "Teacher. Cat! Friend?","What is it?", "Bee", "Hi..."]
    z = tokens(encode(samples,dev)).cpu()
    inv = {v:k for k,v in ABC.items()}
    result = [["".join(inv[k] for k in w if k) for w in row.tolist() if w[0]] for row in z]
    assert result == [["My","dog","s","name","is","Rex"],["Teacher","Cat","Friend"],
                      ["What","is","it"],["Bee"],["Hi"]]
    sizes=[size(Lexical(f)) for f in "CG"]
    assert max(sizes)<1.01*min(sizes),sizes
    print("lexical checks",sizes,flush=True)


def train(tag,dev):
    seed = int(tag[-1])
    torch.manual_seed(975531+seed)
    r = random.Random(497303+seed)
    net=Lexical(tag[0]).to(dev)
    old = checksum(net)
    opt=torch.optim.AdamW(net.parameters(),lr=.004,weight_decay=.0002)
    h = hashlib.blake2b(digest_size=16)
    table = assignments(dev)
    curve=[]
    for j in range(1,STEPS+1):
        ids,match,lines=batch(r,BATCH,dev)
        h.update(("\n".join(lines)+"\n").encode())
        logits=net(ids).reshape(BATCH,20,7)
        loss,read,pair,probs=contest(logits,match,table)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),2.)
        opt.step()
        if j==1 or j%25==0:
            hit=match.gather(-1,probs.argmax(-1,keepdim=True)).sum()
            curve.append(dict(at=j,matched=int(hit),loss=float(loss.detach()),
                              read=float(read.detach()),pair=float(pair.detach())))
            if j==1 or j%250==0:
                print(tag,curve[-1],flush=True)
    final=checksum(net)
    assert final!=old
    place = HOME/CODE
    place.mkdir(exist_ok=True,parents=True)
    torch.save(net.cpu().state_dict(), place/(tag+"_word.pt"))
    save(OUT/CODE/(tag+"_word.json"),dict(tag=tag,initial=old,final=final,training=h.hexdigest(),
                                          parameters=size(net),steps=STEPS,batch=BATCH,curve=curve))


def restore(tag,dev):
    net=Lexical(tag[0])
    net.load_state_dict(torch.load(HOME/CODE/(tag+"_word.pt"),weights_only=True,map_location="cpu"))
    ref=json.loads((OUT/CODE/(tag+"_word.json")).read_text())
    assert ref["final"]==checksum(net)
    return net.to(dev).eval().requires_grad_(False)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("tags",nargs="*")
    cli.add_argument("--device",default="cpu")
    arg=cli.parse_args()
    torch.set_num_threads(1)
    check(arg.device)
    for tag in arg.tags:
        assert tag in {f+s for f in "CG" for s in "123"}
        train(tag,arg.device)
