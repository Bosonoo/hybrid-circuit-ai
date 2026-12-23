"""CUEBOOK. Predict when the current decision needs a memory current.

Unconstrained next-token logits are issued by the frozen author. The switch
sees the same owner's word contact, its own output distribution and speaker
boundary. Training supervision ends with fitting the switch.
"""
import sys
from pathlib import Path
from time import monotonic
from hashlib import sha256
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
from cuebook_memory import N,SPAN
import cuebook_memory as m
import seafold_wire as w

SEED=531713
EPOCHS=8
BATCH=256
RATE=.05
MODES=("off","learned","scrambled","exchange")


def key(x):
    return sha256(x.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


@torch.no_grad()
def examples(model,net,text,labels,data):
    # First reply only. The writer never receives a future target. It is a
    # causal recurrent scan, independent lessons with a true boundary at 0.
    sensory=torch.from_numpy(data["timing_x"]).float()
    rates=torch.from_numpy(data["timing_r"])
    target=torch.from_numpy(data["labels"]).long()
    optic=torch.cat([sensory.amax(1),rates],1)
    train=[]
    for j,t in enumerate(text[:SPAN]):
        keep=target[j]>=0
        assert (keep.sum(1)>0).all()and (t[:,0]==0).all()and(t[:,1]==1).all()
        raw,_=net(t)
        valid=keep.to(t.device)
        loc=t[valid].cpu()
        assert torch.equal(loc.eq(2),keep.cumsum(1)[keep]==1)
        assert (labels[j][valid]>=0).all()
        y=optic[j*16:(j+1)*16]
        f=model.features(raw[valid].cpu(),y[:,None].expand(-1,224,-1)[keep],loc==2)
        assert f.shape==(int(keep.sum()),model.width)and torch.isfinite(f).all()
        train.append(f)
        if j in (0,17,35,71):print("currents",j+1,flush=True)
    return torch.cat(train),target[target>=0]


def train_gate(model,x,y,i,scramble):
    gate=model.weights
    with torch.no_grad():
        gate.weight.zero_()
        gate.bias.zero_()
    optim=torch.optim.Adam(gate.parameters(),lr=RATE,weight_decay=0.)
    order=torch.Generator().manual_seed(SEED+i)
    rotate=torch.Generator().manual_seed(SEED*3+i)
    weights=torch.tensor([1.,8.,8.,8.,8.])
    records=[]
    for epoch in range(EPOCHS):
        keys=y[torch.randperm(len(y),generator=rotate)]if scramble else y
        for pos in torch.randperm(len(y),generator=order).split(BATCH):
            optim.zero_grad(set_to_none=True)
            z=gate(x[pos])
            risk=F.cross_entropy(z,keys[pos],weight=weights)
            risk.backward()
            norm=torch.nn.utils.clip_grad_norm_(gate.parameters(),1.,error_if_nonfinite=True)
            optim.step()
            records.append([float(risk.detach()),float(norm),len(pos),
                            int(z.argmax(1).eq(keys[pos]).sum()),int(keys[pos].eq(y[pos]).sum())])
    with torch.no_grad():
        guess=gate(x).argmax(-1)
        counts=torch.bincount(5*y+guess,minlength=25).reshape(5,5)
    return dict(rows=len(x),epochs=EPOCHS,lr=RATE,batch=BATCH,classes=counts.tolist(),
                values=w.flat(gate),updates=records)


def train(p,net,text,labels,i,a,base):
    started=monotonic()
    p.mkdir(exist_ok=False)
    writer=w.flat(net)
    model,facts=m.rebuild(i,a)
    frozen=w.flat(model.net)
    settings=dict(seed=i,writer=writer,source=base,framework=str(torch.__version__),
           data=w.stamp(m.direct(a)),order=SEED+i,block=BATCH,rate=RATE,epochs=EPOCHS,
           memory=frozen,ticks=SPAN*16,arms=list(MODES))
    setup=w.write(p/"settings.json",settings)
    before=monotonic()
    x,y=examples(model,net,text,labels,a)
    middle=monotonic()
    records={}
    for arm in ("learned","scrambled"):
        trace=train_gate(model,x,y,i,arm=="scrambled")
        assert w.dump_flat(p/(arm+".f32"),model.weights)==trace["values"]
        records[arm]=trace
    assert writer==w.flat(net)and frozen==w.flat(model.net)
    # Save the bank and mixtures for exact reconstruction only in the private workspace.
    assert w.dump_flat(p/"reader.f32",model.net)==frozen
    query=model.mixtures.detach().cpu().numpy()
    with (p/"mixture.f32").open("xb")as stream:stream.write(query.astype("<f4").tobytes())
    assert w.digest(p/"mixture.f32")==key(model.mixtures)
    fit=dict(settings=setup,input=key(x),labels=key(y),mixture=key(model.mixtures),
           records=records,evidence={k:v for k,v in facts.items() if k!="mixtures"},
           build=before-started,read=middle-before,seconds=monotonic()-started)
    w.write(p/"training.json",fit)
    print("switch fit",i,len(x),model.width,round(fit["seconds"],3),flush=True)


def load(p,a,writer,origin):
    settings=w.read(p/"settings.json")
    assert settings["writer"]==w.flat(writer) and settings["source"]==origin
    assert settings["data"]==w.stamp(m.direct(a))and settings["arms"]==list(MODES)
    out=w.read(p/"training.json")
    assert out["settings"]==w.digest(p/"settings.json")
    reader=m.b.make(settings["seed"],"recent",N)
    facts=out["evidence"]
    assert facts["reader"]==settings["memory"]
    w.load_flat(p/"reader.f32",reader,facts["learnt"]-48,settings["memory"])
    src=p/"mixture.f32"
    assert w.digest(src)==out["mixture"]
    mask=torch.from_file(str(src),size=48,dtype=torch.float32).view(3,16)
    assert mask.isfinite().all() and mask.min()>=0 and torch.allclose(mask.sum(1),torch.ones(3))
    model=m.Readout(a,reader,mask).requires_grad_(False).eval()
    assert model.width==facts["columns"]and model.length==facts["letters"]
    return model,out


def select(p,model,out,arm):
    assert arm in MODES
    if arm!="off":
        family="learned" if arm=="exchange"else arm
        w.load_flat(p/(family+".f32"),model.weights,out["evidence"]["gate"],out["records"][family]["values"])
