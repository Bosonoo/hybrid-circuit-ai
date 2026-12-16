"""R3TR. The old cells, fresh modifiers, and a new word-order reversal."""
import argparse
from itertools import product
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from region import CODE,create,OUT,checksum,TAGS
from region_practice import BASE,FRESH,Deck,check
from trail_test import (Packet,Cards,sample,unique,fingerprint,examination,measure,packet,save,
                        N,settings,SALTS)

NEW=(346087,787241)
ORDER=(137861,930803)
RESERVE={
    **BASE,
    "go":("kindly go from {} to {}.","move from {} straight to {}.",
          "link {} directly to {}.","after {} go straight to {}."),
    "back":("kindly go to {} from {}.","move to {} straight from {}.",
            "reach {} directly from {}.","go straight to {} after {}."),
    "ignore":("skip the link from {} to {}.","do not walk to {} from {}.",
              "ignore moving from {} to {}.","imagine {} is reached from {}."),
    "follow":("can you trace from {}?","kindly start with {}.","start over at {}."),
}
COUNTER={
    **BASE,
    "go":("now go from {} to {}.","kindly move from {} to {}.",
          "then walk from {} to {}.","please go from {} to {}."),
    "back":("now go to {} from {}.","kindly move to {} from {}.",
            "then walk to {} from {}.","please go to {} from {}."),
    "ignore":RESERVE["ignore"],"follow":RESERVE["follow"],
}
# The two single-operand groups used below are different from the
# practice queries except for the narrow visual teaching grammar.


def reversal(words,salt,b=N):
    r=np.random.default_rng(salt)
    cards=Cards("cpu",salt*2+3,True)
    names=sample(r,b,5,words.n)
    shape=cards.world.motifs[unique(r,len(cards.world.motifs),b)]
    identity=np.arange(b)
    order=r.random((b,3)).argsort(1)
    show=words.code(r,"show",names[identity[:,None],order])
    # The first common edges are phrased in the original familiar grammar.
    # Construct them separately to keep this a test of the new order.
    basic=Deck("cpu",True,BASE)
    common=np.stack((basic.code(r,"go",names[:,3],names[:,0]),
                     basic.code(r,"go",names[:,4],names[:,1])),1)
    edges=common[identity[:,None],r.random((b,2)).argsort(1)]
    first=r.integers(2,size=b)
    x=np.where(first,names[:,3],names[:,4])
    y=np.where(first,names[:,4],names[:,3])
    rng=r.bit_generator.state
    go=words.code(r,"go",x,y)
    r.bit_generator.state=rng
    back=words.code(r,"back",x,y)
    # Forward means 3 -> 4 when x is the first source. In that story
    # the first source now reaches card 1, via 4. In the other story
    # card 0 is still the terminal when asking from the first source.
    a=r.integers(2,size=b).astype(bool)
    d=np.where(a,first,1-first)
    select=np.concatenate((d,1-d))
    direction=np.concatenate((np.where(a,go,back),np.where(a,back,go)))
    question=words.code(r,"follow",names[:,3])
    marks=torch.full((b,7),-1,dtype=torch.long)
    marks[:,:3]=torch.from_numpy(order)
    frames,positions=cards.draw(shape,marks)
    twice=lambda z:torch.cat((z,z),0)
    def line(name):
        w=getattr(words,name)
        v=getattr(basic,name)
        return torch.cat((twice(w[show]),twice(v[edges]),w[direction][:,None],
                          twice(w[question][:,None])),1)
    text=line("letters")
    assert torch.equal(text[:b,:5],text[b:,:5]) and torch.equal(text[:b,6:],text[b:,6:])
    assert ((text[:b,5]!=text[b:,5]).any(-1).sum(-1)==2).all()
    code=(text[:,5].long()*(32**torch.arange(text.size(-1)))).sum(-1)
    assert torch.equal(code[:b].sort(1).values,code[b:].sort(1).values)
    cue=Packet(line("end"),text,twice(frames))
    point=twice(positions[:,-1])[torch.arange(2*b),torch.tensor(select)]
    assert (point[:b]!=point[b:]).all()
    return cue,point,fingerprint((*cue,point))


def order_score(model,order,dev):
    pack,point,proof=order
    which=[]
    for idx in torch.arange(len(point)).split(32):
        obs=packet(pack,idx,dev)
        out,_=model(obs,ticks=8)
        which.append(out.point.argmax(-1).cpu())
    ids=torch.cat(which)
    bit=lambda a:"".join(map(str,a.int().tolist()))
    return dict(test=proof,correct=bit(ids==point),changed=bit(ids[:len(point)//2]!=ids[len(point)//2:]))


@torch.inference_mode()
def evaluate(tags,dev):
    assert check(FRESH) and check(RESERVE) and check(COUNTER)
    models={tag:create(tag,dev) for tag in tags}
    docs={tag:dict(tag=tag,checksum=checksum(model.control),worlds=N,panels=[],order=[])
          for tag,model in models.items()}
    for fresh,templates,salts in ((0,BASE,SALTS),(1,FRESH,SALTS),(2,RESERVE,NEW)):
        words=Deck("cpu",True,templates)
        for salt,d,e in product(salts,(1,2,4,8),(False,True)):
            case=examination(words,salt,d,fresh,echo=e)
            for tag,model in models.items():
                report=measure(model,case,dev,width=64)
                docs[tag]["panels"].append(dict(salt=salt,depth=d,fresh=fresh,echo=e,
                                                test=case.proof,**report))
            if e:
                print("measured",fresh,salt,d,flush=True)
    book=Deck("cpu",True,COUNTER)
    for salt in ORDER:
        data=reversal(book,salt)
        for tag,model in models.items():
            docs[tag]["order"].append(dict(salt=salt,**order_score(model,data,dev)))
    for tag in tags:
        save(OUT/CODE/(tag+"_test.json"),docs[tag])


def check_inputs():
    for material in (FRESH,RESERVE,COUNTER):
        print("separate",check(material))
    for fresh,templates in enumerate((BASE,FRESH)):
        from trail_world import Words
        fast=Deck("cpu",True,templates)
        slow=Words("cpu",True,fresh)
        assert slow.stamp==fast.stamp and slow.ranges==fast.ranges
    pack,pt,stamp=reversal(Deck("cpu",True,COUNTER),13041,b=14)
    print("order invariants",len(pt),stamp)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--check",action="store_true")
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--jobs",nargs="+")
    opt=cli.parse_args()
    settings()
    if opt.check:
        check_inputs()
    if opt.jobs:
        evaluate(opt.jobs,opt.device)
