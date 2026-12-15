"""CAM. Replay another trial's selection of inputs, never its signal values."""
from pathlib import Path
import argparse
import sys
import hashlib
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from rejoin import (kept,advance,DECODE,WORK,endpoint,clock,save_json,symbols,feedhash,
                    PANELS,challenge,cases,ORDER)

VARIANTS = ("own","other","partner","time","fixed")
SIZE = 96


def counter(indices,group):
    # batch, ticks, receiver, rank. Count selected senders in one
    # complete story including every tick and every question.
    b,t,n,k = indices.shape
    flat = indices.reshape(-1,group*t,n,k).transpose(1,2).reshape(-1,n,group*t*k)
    z = torch.zeros(b//group,n,n,dtype=torch.int32)
    return z.scatter_add_(-1,flat.long(),torch.ones_like(flat,dtype=z.dtype))


def most(own,total,g):
    b,t,n,k = own.shape
    diff = total-counter(own,g)
    diff.diagonal(dim1=1,dim2=2).fill_(-1)
    freq = torch.argsort(diff,dim=-1,descending=True,stable=True)[:,:,:k]
    return freq.repeat_interleave(g,dim=0).unsqueeze(1).expand(b,t,n,k)


def exchange(all_ids,start,group,total):
    b = all_ids[start:start+SIZE]
    assert len(b)%group==0
    other = (torch.arange(len(b))+start+group)%len(all_ids)
    partner = torch.arange(len(b)).reshape(-1,group).roll(-1,1).flatten()
    return dict(own=b,other=all_ids[other],partner=b[partner],time=b.flip(1),
                fixed=most(b,total,group))


def same_count(ours,new):
    b,n,k = ours.shape
    box = torch.zeros((b,n,n),dtype=torch.bool)
    box.scatter_(2,ours.long(),True)
    return int(box.gather(2,new.long()).sum())


def gather(paths,mask):
    raw = paths.clone()
    raw.diagonal(dim1=1,dim2=2).zero_()
    slots = paths.gather(2,mask.long())
    return raw.sum(-1)-slots.sum(-1)


@torch.no_grad()
def probe(net,t,panel):
    group = 2 if panel=="S" else 3
    h = hashlib.blake2b(digest_size=12)
    feedhash(h,t)
    p = net.physical()
    selected = []
    result = {"full":[],"top":[]}
    common = {k:0 for k in VARIANTS}
    def ready(i):
        x = torch.from_numpy(t.x[:t.end+DECODE+1,i:i+SIZE])
        u = net.drive(x)
        orig = net.zero(x[0])
        for e in u[:t.start]:
            orig = net.step(orig,e,p)
        return orig,u[t.start:]
    def emit(name,s):
        y = net.read(s,p)
        assert torch.isfinite(y).all()
        result.setdefault(name,[]).append(y.argmax(1))
    for i in range(0,len(t.y),SIZE):
        s,q = ready(i)
        intact = s
        tick = []
        def record(paths,label):
            _,vals,others,ids = kept(paths,"top",group,None)
            tick.append(ids.to(torch.uint8))
            return others.sum(-1)-vals.sum(-1)
        for e in q:
            intact = net.step(intact,e,p)
            s,_ = advance(net,s,e,p,"top",withdraw=record)
        emit("full",intact)
        emit("top",s)
        selected.append(torch.stack(tick,1))
    tape = torch.cat(selected)
    total = sum(counter(u,group).sum(0) for u in selected)
    assert total.sum()==tape.numel()
    assert total.diagonal().sum()==0
    for i in range(0,len(t.y),SIZE):
        start,q = ready(i)
        schedules = exchange(tape,i,group,total)
        for label,ids in schedules.items():
            s = start
            for j,e in enumerate(q):
                mask = ids[:,j]
                common[label] += same_count(schedules["own"][:,j],mask)
                def cut(paths,key):
                    return gather(paths,mask)
                s,_ = advance(net,s,e,p,label,withdraw=cut)
            emit(label,s)
    out = {k:symbols(torch.cat(v)) for k,v in result.items()}
    assert out["own"]==out["top"] and common["own"]==tape.numel()
    return dict(inputs=h.hexdigest(),gold=symbols(t.y),answer=out,entries=tape.numel(),
                shared=common,schedule=hashlib.blake2b(tape.numpy().tobytes(),digest_size=12).hexdigest())


def inspect(n,tag):
    net,meta = endpoint(n,"cpu",tag)
    seed = int(n[1])
    z = {p:probe(net,(challenge if p=="S" else cases)(seed,p),p) for p in PANELS}
    save_json(WORK/f"CAM_{tag}_{n}_result.json",dict(meta=meta,panels=z))
    print(clock(),tag,n,"recorded")


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+",choices=ORDER)
    ap.add_argument("--source",default="CA1",choices=("CA1","CA1R"))
    a = ap.parse_args()
    torch.set_num_threads(1)
    for n in a.names:
        inspect(n,a.source)
