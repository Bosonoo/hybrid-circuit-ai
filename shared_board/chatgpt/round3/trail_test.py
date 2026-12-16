"""R3T. Two histories differ at one middle relation and nowhere else."""
import argparse
from collections import namedtuple
from pathlib import Path
import sys

import numpy as np
import torch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from trail import Packet, think, beat, create, CODE, OUT, checksum
from trail_world import Words, Cards, sample, pools, fingerprint, unique
from trail_train import settings, save

Case = namedtuple("Case","story query direct cycle point stale name drawing depth fork proof")
SALTS = (134111,883213)
N = 128
TIME = (0,1,2,4,8)


def examination(book,salt,depth,fresh,b=N,echo=False):
    r=np.random.default_rng([salt,depth])
    schedule=np.random.default_rng([salt,depth,6691])
    cards=Cards("cpu",salt+depth*16,True)
    names=sample(r,b,16,book.n)
    identity=np.arange(b)
    forms=cards.world.motifs[unique(r,len(cards.world.motifs),b)]
    order=r.random((b,3)).argsort(1)
    teach=book.code(r,"show",names[identity[:,None],order])
    # A common path runs into a fork. Both branches have the same
    # length. Decoys form their own two-node cycle disconnected from it.
    pivot=depth//2
    at=3+pivot
    width=depth-pivot-1
    routes=[list(range(at+1+k*width,at+1+(k+1)*width))+[k] for k in (0,1)]
    assert max(routes[0]+routes[1]+[at])<14
    common=[(i,i+1) for i in range(3,at)]
    for spec in routes:
        common.extend(zip(spec,spec[1:]))
    common.extend([(14,15),(15,14)])
    prior=np.repeat(book.link(r,names[:,at],names[:,2])[:,None],10 if echo else 1,1)
    standard=[book.link(r,names[:,a],names[:,z]) for a,z in common]
    # Replay precisely the same lexical randomness for the other branch.
    direction=schedule.integers(2,size=b)
    state=r.bit_generator.state
    def fork(which):
        last=np.choose(which,[names[:,q[0]] for q in routes])
        return book.link(r,names[:,at],last)
    first=fork(direction)
    r.bit_generator.state=state
    second=fork(1-direction)
    layout=schedule.random((b,len(standard)+1)).argsort(1)
    no=book.code(r,"ignore",names[:,at],names[:,2])
    def story(switch):
        edges=np.stack(standard+[switch],1)[identity[:,None],layout]
        return np.concatenate((teach,prior,edges,no[:,None]),1)
    a,b2=story(first),story(second)
    assert ((a!=b2).sum(1)==1).all()
    lines=torch.from_numpy(np.concatenate((a,b2),0))
    unit=book.letters[lines]
    difference=(unit[:b]!=unit[b:]).any(-1)
    assert torch.equal(difference.sum((1,2)), torch.ones(b,dtype=torch.long))
    # The same teacher marks, ordering, noise and layouts across twins.
    marks=torch.full((b,a.shape[1]+1+(0 if echo else 9)),-1,dtype=torch.long)
    marks[:,:3]=torch.from_numpy(order)
    frames,positions=cards.draw(forms,marks)
    if not echo:
        # Drop only the extra nine lectures. Keep identical layouts,
        # gestures, noise, branch choices and last query across variants.
        frames=torch.cat((frames[:,:4],frames[:,13:]),1)
    assert frames.size(1)==a.shape[1]+1
    duplicate=lambda v:torch.cat((v,v),0)
    history=Packet(book.end[lines],unit,duplicate(frames[:,:-1]))
    def enquire(source):
        q=book.code(r,"follow",names[:,source])
        return Packet(duplicate(book.end[q][:,None]),duplicate(book.letters[q][:,None]),
                      duplicate(frames[:,-1:]))
    query,direct,cycle=enquire(3),enquire(2),enquire(14)
    twins=torch.from_numpy(np.concatenate((direction,1-direction),0))
    rows=torch.arange(2*b)
    place=duplicate(positions[:,-1])
    actual=place[rows,twins]
    previous=place[:,2]
    assert (actual!=actual.roll(b)).all() and (actual!=previous).all()
    name=book.spelling[duplicate(torch.from_numpy(names))[rows,twins]]
    pen=duplicate(forms)[rows,twins]
    # Validate the reference by tracing the hidden graph, before joining
    # the labels to the examiner. Only the four raw packets reach the model.
    for selected in (direction,1-direction):
        nxt=np.tile(np.arange(16),(b,1))
        nxt[:,at]=2
        for left,right in common:
            nxt[:,left]=right
        nxt[:,at]=np.choose(selected,[path[0] for path in routes])
        x=np.full(b,3)
        for _ in range(depth):
            assert (x>=3).all()
            x=nxt[identity,x]
        assert np.array_equal(x,selected)
    proof=fingerprint((*history,*query,*direct,*cycle,actual,previous,name,pen))
    return Case(history,query,direct,cycle,actual,previous,name,pen,depth,pivot+1,proof)


def packet(p,idx,dev):
    return Packet(*(v.index_select(0,idx).to(dev) for v in p))


def measure(net,exam,dev,width=32):
    n=len(exam.point)//2
    pieces={}
    maxima=[]
    for j in range(0,n,width):
        r=torch.arange(j,min(j+width,n))
        index=torch.cat((r,r+n))
        size=len(r)
        target=exam.point[index].to(dev)
        donor=target.roll(size)
        observed=net.observe(packet(exam.story,index,dev))
        follow=packet(exam.query,index,dev)
        state=net.observe(follow,observed)
        view=state
        scores={}
        def point(st):
            return net.output(st).point.argmax(-1)
        for t in range(9):
            if t:
                view=beat(view)
            if t in TIME:
                scores["p"+str(t)]=point(view)==target
            if t==exam.fork:
                transferred=view._replace(charge=view.charge.roll(size,0))
                scores["pulse"]=point(think(transferred,8-t))==donor
        scores["stale"]=point(view)==exam.stale[index].to(dev)
        # The control spends the same eight ticks with feedback from
        # the previous excitation removed. Each starts from the source.
        timer=state
        for _ in range(8):
            timer=beat(timer._replace(charge=state.charge))
        scores["equal"]=point(timer)==target
        assert torch.equal(scores["p1"],scores["equal"])
        changed=state._replace(conductance=state.conductance.roll(size,0))
        scores["links"]=point(think(changed,8))==donor
        blank=follow._replace(pixels=torch.zeros_like(follow.pixels))
        drawn=net(blank,observed,8)[0]
        scores["spell"]=(drawn.reverse.argmax(-1)==exam.name[index].to(dev)).all(-1)
        scores["draw"]=(drawn.pen.argmax(-1)==exam.drawing[index].to(dev)).all(-1)
        ordinary=net.observe(packet(exam.direct,index,dev),observed)
        circle=net.observe(packet(exam.cycle,index,dev),observed)
        scores["direct"]=point(think(ordinary,8))==exam.stale[index].to(dev)
        scores["reject"]=point(think(circle,8))==3
        scores["complete"]=torch.stack([scores[k] for k in
                           ("p8","spell","draw","direct","reject")]).all(0)
        assert torch.equal(state.conductance,view.conductance)
        maxima.append((view.charge.sum(-1)-1.).abs().amax())
        for k,x in scores.items():
            pieces.setdefault(k,[]).append(x.view(2,size))
    bits={k:"".join(map(str,torch.cat(v,1).reshape(-1).int().tolist())) for k,v in pieces.items()}
    drift=float(torch.stack(maxima).max())
    assert drift<=1.e-4,drift
    return dict(bits=bits,mass=drift)


@torch.inference_mode()
def run(tags,dev,code=CODE,factory=create,salts=SALTS):
    models={tag:factory(tag,dev) for tag in tags}
    docs={tag:dict(tag=tag,checksum=checksum(net.control),worlds=N,panels=[])
          for tag,net in models.items()}
    for fresh in (False,True):
        words=Words("cpu",True,fresh)
        for salt in salts:
            for depth in (1,2,4,8):
                for echo in (False,True):
                    exam=examination(words,salt,depth,fresh,echo=echo)
                    for tag,model in models.items():
                        result=measure(model,exam,dev)
                        docs[tag]["panels"].append(dict(salt=salt,depth=depth,fresh=fresh,echo=echo,
                                                        test=exam.proof,**result))
                        save(OUT/code/(tag+"_test.json"),docs[tag])
                print("finished",fresh,salt,depth,flush=True)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("--device",default="cuda")
    cli.add_argument("--jobs",nargs="+",required=True)
    opt=cli.parse_args()
    settings()
    run(opt.jobs,opt.device)
