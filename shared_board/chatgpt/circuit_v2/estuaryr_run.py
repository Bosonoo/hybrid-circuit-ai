"""ESTUARYR. Selective projection from the natural feedback response."""
from pathlib import Path
from time import monotonic
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import numpy as np
import torch
import estuary_run as parent
from estuary_run import (e,r,material,held_material,layout,COUNT,N,stamp,
                         pause,learn,ask,old_deck,DEPTH,snapshot)
from signpost_cell import see

DRAW=9301349
KEY=("base","chain","oneway","parallel","align","rotate","reflect","always")
ACTIVE=KEY[4:]


def site(h,i,kind):return h/f"v2estuaryr{kind}{i}"


def method():
    return {**parent.method(),"estuaryr_run":r.digest(Path(__file__))}


def cards():
    rng=np.random.default_rng(DRAW)
    used={t.tobytes()for parts in (material(),held_material())for a in parts for t in a.reshape(-1,25)}
    other=parent.cards()[1]
    used.update(t.tobytes()for a,_,_ in other for t in a.reshape(-1,25))
    pool=[]
    while len(pool)<COUNT*37*2:
        for u in rng.integers(2,size=(16000,25),dtype=np.uint8):
            if 9<=u.sum()<=16 and u.tobytes()not in used:
                used.add(u.tobytes())
                pool.append(u)
                if len(pool)==COUNT*37*2:break
    pics=np.stack(pool).reshape(37,COUNT,2,25)
    index=np.arange(N)
    dup=lambda a:a.repeat(2,axis=0)
    x=dup(rng.integers([1,1],[63,35],size=(COUNT,2)))
    pairs=[(dup(a),dup(layout(rng,COUNT)),dup(rng.integers(0,2,COUNT)))for a in pics]
    pairs[0][2][:]^=index%2
    icons,first,y=pairs[0]
    # Teaching repeats and corrections use other positions, same nominal pair.
    again=[(icons,dup(layout(rng,COUNT)),y)for _ in range(3)]
    end=dup(layout(rng,COUNT))
    while True:
        same=(end==first).all(2).any(1)
        if not same.any():break
        end[same]=dup(layout(rng,int(same.sum())//2))
    order=dup(rng.integers(0,2,COUNT))
    return (x,pairs,again,end,order,
            stamp(x,*(s for b in pairs+again for s in b),end,order))


class Write(e.Levels):
    def __init__(self,net,scheme):
        super().__init__(net,"chain"if scheme in ACTIVE else scheme)
        self.scheme=scheme
        self.considered=0
        self.enabled=0
        self.reversed=0
        self.changed=0
        self.extra_clip=0

    def tick(self,hand,image,state):
        movement,after,raw,score=super().tick(hand,image,state)
        if self.scheme not in ACTIVE or after.memory is state.memory:
            return movement,after,raw,score
        signal=see(image)[5]
        sensed=signal.amax(1)>0
        assert not movement.any()and sensed.any()
        key=state.eligibility
        direction=torch.nn.functional.normalize(key,dim=1,eps=1.e-8)
        drive=self.update(torch.zeros_like(key),key,signal)
        u=(drive*direction).sum(1)
        before=state.memory[:,1]
        old=(before*direction).sum(1)
        sim=old/before.norm(dim=1).clamp_min(1.e-8)
        admit=sensed&u.ne(0)&key.norm(dim=1).gt(1.e-8)
        if self.scheme!="always":admit&=sim.abs()>=.35
        slow=after.memory[:,1:]
        projecting=(slow*direction[:,None]).sum(-1)
        desire=projecting.abs()
        if self.scheme!="reflect":
            decay=desire.new_tensor([.5,.25,.125])
            desire=torch.maximum(desire,u.abs()[:,None]*decay[None])
        change=(u.sign()[:,None]*desire-projecting)*admit[:,None]
        axis=direction.roll(7,1)if self.scheme=="rotate"else direction
        temp=slow+change[:,:,None]*axis[:,None]
        self.considered+=int(sensed.sum())
        self.enabled+=int(admit.sum())
        self.reversed+=int((admit&(old*u<0)).sum())
        self.changed+=int((temp!=slow).sum())
        self.extra_clip+=int((temp.abs()>1).sum())
        out=torch.cat([after.memory[:,:1],temp.clamp(-1,1)],1)
        assert torch.equal(out[:,0],after.memory[:,0])
        return movement,after._replace(memory=out),raw,score


def numbers(net):
    return dict(gates=net.considered,admit=net.enabled,opposed=net.reversed,
                altered=net.changed,overflow=net.extra_clip)


def panel(net,hand,q,exam):
    x,pairs,repeats,end,order,seal=cards()
    s=(x,np.zeros(N,bool),net.initial(N),np.ones(N,bool))
    events,probes,resumes,adjacent={},{},{},{}
    def show(label,start,scene):
        prev=numbers(net)
        n,events[label]=learn(net,hand,start,scene)
        events[label].update({k:v-prev[k]for k,v in numbers(net).items()})
        return n
    def branch(label,start):
        new,resumes[label]=pause(start,q/(label+".npz"),exam)
        return new
    def review(name,state,y):
        probes[name]=ask(net,hand,state,pairs[0][0],y,end,order)
    def neighbour(name,state):
        other,_,teacher=pairs[4]
        adjacent[name]=ask(net,hand,state,other,teacher,end,order)
    def course(name,head,y):
        start=branch(name+"_begin",head)
        review(name+"_0",start,y)
        for k,card in enumerate(pairs[5:],1):
            start=show(name+"_"+str(k),start,card)
            if k in DEPTH:
                if k==8:
                    start=branch(name+"_middle",start)
                    if name!="once":neighbour(name+"_8",start)
                review(name+"_"+str(k),start,y)
    y=pairs[0][2]
    first=show("first",s,pairs[0])
    course("once",first,y)
    now=first
    for k in range(1,5):
        now=show("prefix"+str(k),now,pairs[k])
        if k in (2,4):now=show("repeat"+str(k),now,repeats[k//2-1])
    saved=branch("prior",now)
    neighbour("retain_0",saved)
    rev=show("revision",saved,(*repeats[2][:2],1-y))
    assert snapshot(saved)==snapshot(now)
    neighbour("revise_0",rev)
    course("retain",saved,y)
    course("revise",rev,1-y)
    assert len(events)==104
    return dict(deck=seal,events=events,probes=probes,neighbour=adjacent,files=resumes,
                clipped=net.clipped,operations=net.components,**numbers(net))


@torch.inference_mode()
def run(h,i,kind,phase):
    assert kind in ("signed","gru")and i in (1,2,3)and phase in ("exam","replay")
    path=site(h,i,kind)
    path.mkdir(exist_ok=True)
    old=r.directory(h,kind,i)
    trained,hand,cfg=r.restore(h,kind,i)
    assert r.raw_weights(hand)==cfg["hand"]
    manifest=dict(method=method(),settings=r.digest(old/"settings.json"),
                  fit=r.digest(old/"result.json"),owner=r.raw_weights(trained),arm=kind,
                  seed=i,engine=str(torch.__version__),count=cfg["count"],
                  impulse=e.impulse(),grid=list(DEPTH),seed_images=DRAW)
    for name in KEY if phase=="exam"else KEY[::-1]:
        t=monotonic()
        root=path/name
        root.mkdir(exist_ok=True)
        dst=root/(phase+".json")
        if dst.exists():
            assert r.read(dst)["proof"]["config"]==manifest
            continue
        model=Write(trained,name)
        assert r.raw_weights(model)==manifest["owner"]
        control=old_deck(model,hand,old)
        model.considered=model.enabled=model.reversed=model.changed=model.extra_clip=0
        study=panel(model,hand,root,phase=="exam")
        assert r.raw_weights(model)==manifest["owner"]and r.raw_weights(hand)==cfg["hand"]
        proof=dict(config=manifest,method=name,baseline=control,study=study,
                   memory=model.levels*32,extra=(model.levels-1)*32)
        if phase=="replay":assert proof==r.read(root/"exam.json")["proof"]
        r.store(dst,dict(proof=proof,seconds=monotonic()-t))
        print("ESTUARYR",i,kind,name,phase,control["crowd"]["correct"],round(monotonic()-t,1),flush=True)


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3],sys.argv[4])
