"""Interleaved integration practice. Same speaker, hand, learned retina and clocks."""
from pathlib import Path
import argparse
import sys
import time
import math
import hashlib
import torch
import torch.nn.functional as F

sys.path.insert(0,str(Path(__file__).resolve().parent))
from practice_mix import PracticeMix,MIX,Q,T,OLD,NEW
from companion import Session,Spoken,load
from lessons import WORK,load_json,save_json
from train import setup,put,clock
from assemble import digest
from pulse import count

STEPS = 11200
FROZEN = ("wires.","ink.","hand.","to_hand.","retina.","edit.talk.")


def build(name,c,device):
    net,old = load(name,c,device,"I1")
    assert digest(net.state_dict())==old["model_hash"]
    for k,x in net.named_parameters():
        x.requires_grad_(k!="slow" and not k.startswith(FROZEN))
    return net.train(),old


def path(net,b,fixed,hard=False):
    """Fuse consecutive messages. The text state never reads future input
    or the motor voltages. The previous frame cannot supply an answer."""
    q = b.terms[:,:,:Q]
    n,t = q.shape[:2]
    spoken = net.hear(q,weights=fixed)
    ids = q[...,0].long()
    w = net.wires(ids).tanh()
    total = (w.sum(-2)/ids.ne(0).sum(-1,keepdim=True).clamp_min(1).sqrt()).tanh()
    h = spoken.context.reshape(n,t,-1)
    z = net.command(torch.cat((.45*h,total,total),-1))[0].flatten(0,1)
    drive = net.to_hand(z)
    zero = net.hand.sense(None,drive)
    look = net.hand.sense(b.frames,drive[b.index])
    appearance = zero.appearance.index_copy(0,b.index,look.appearance)
    context = net.voice(spoken.context,z,appearance)
    raw = net.original(q.flatten(0,1),context)
    aim,call,voice,page = net.edit(raw,context.reshape(n,t,-1),hard=hard)
    return spoken._replace(context=voice),look,aim,call,page


def objective(net,b):
    weights = net.physical()
    spoken,look,aim,decide,_ = path(net,b,weights)
    target = b.terms[:,:,Q:].flatten(0,1)
    lp = net.logprob(spoken,target,weights)
    word = -(lp*target[...,0].ne(0)).sum(1).reshape(len(b.terms),-1)
    # Ask for actual movement and velocity using the same frozen motor cells.
    pred,speed,_ = net.hand.step(look,b.pos)
    act = F.binary_cross_entropy_with_logits(pred,b.moves)
    emphasis = 1.+5./(1.+b.velocity.square().sum(-1))
    velocity = ((speed-b.velocity).square().mean(-1)*emphasis).mean()/36.
    gate = F.binary_cross_entropy_with_logits(decide,b.wants)
    plan = net.ink.paint(aim[b.taps]).reshape(len(b.taps),-1,4)
    error = plan[:,:,:2]-b.paths
    dist = error.square().mean(-1)
    first = (b.signals[:,:,1]-F.pad(b.signals[:,:-1,1],(1,0))).clamp_min(0.)
    sharp = (dist.square().mean(1)+1.e-12).sqrt().mean()
    movement = (100.*dist.mean()+40.*sharp+110.*(dist*first).sum()/first.sum()
                +16.*error.diff(dim=1).square().mean())
    contact = F.binary_cross_entropy_with_logits(plan[:,:,2:],b.signals)
    return torch.stack((.65*word[:6].mean(),word[6:12].mean(),1.8*word[12:OLD].mean(),
                        1.6*word[OLD:].mean(),1.4*act,24.*velocity,2.*gate,movement,contact))


def scale(k):
    a = .55 if k.startswith(("think.","plastic.")) else 1.
    if k.startswith(("speak.","emit.","choice.")):
        a = .15
    if k.startswith(("listen.","focus.","to_voice.")) or k=="pos":
        a = .38
    if k.startswith(("edit.tune.","edit.favour.","edit.key.")):
        a = .12
    if k.endswith((".pair",".logit_g",".rest")):
        a *= 4.
    return a


def fit(name,c,ds,table,device):
    stem = f"I1R_{name}"
    if (WORK/f"{stem}.pt").exists():
        print(stem,"present")
        return
    net,base = build(name,c,device)
    seed = int(name[1])
    meta = dict(name=name,base="I1",parent=base["practice"],model_parent=base["model_hash"],
                retinal=base["retinal"],bank=base["bank"],front=base["practice"],eye_hash=base["eye_hash"],
                total=sum(p.numel() for p in net.parameters()),trainable=count(net),
                state=sum(t.numel() for t in net.start(1)),updates=0,milestones=[],started=clock())
    print(clock(),stem,meta["trainable"],flush=True)
    groups = {}
    for k,v in net.named_parameters():
        if v.requires_grad:
            groups.setdefault(scale(k),[]).append(v)
    opt = torch.optim.AdamW([dict(params=v,scale=k) for k,v in groups.items()],lr=.0016,
                            weight_decay=.0007,fused=device=="cuda")
    history = hashlib.blake2b(digest_size=12)
    terms = torch.zeros(9,device=device)
    start = time.perf_counter()
    for j in range(STEPS):
        rate = .0016*min((j+1)/260.,1.)*(.015+.4925*(1.+math.cos(math.pi*j/STEPS)))
        for g in opt.param_groups:
            g["lr"] = rate*g["scale"]
        opt.zero_grad(set_to_none=True)
        loss = objective(net,ds.batch(table,seed,j,history))
        loss.sum().backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.5)
        opt.step()
        terms += loss.detach()
        if (j+1)%400==0:
            mean = (terms/400).tolist()
            assert all(map(math.isfinite,mean))
            terms.zero_()
            meta.update(ended=clock(),updates=j+1,practice=history.hexdigest(),
                        elapsed=round(time.perf_counter()-start,3))
            meta["milestones"].append(dict(update=j+1,loss=[round(v,8) for v in mean]))
            if j+1==STEPS:
                reference,prior = load(name,c,"cpu","I1")
                params = net.state_dict()
                trained = {k for k,p in net.named_parameters() if p.requires_grad}
                assert all(torch.equal(v,params[k].cpu()) for k,v in reference.state_dict().items() if k not in trained)
                assert base==prior and meta["state"]==base["state"] and meta["total"]==base["total"]
                meta["model_hash"] = digest(params)
                meta["body_hash"] = digest({k:v for k,v in params.items() if not k.startswith("retina.")})
                assert meta["eye_hash"]==digest({k:v for k,v in params.items() if k.startswith("retina.")})
                put(net,stem,meta)
            save_json(WORK/f"{stem}_train.json",meta)
            print(clock(),stem,j+1,flush=True)


def check(ds,table,c,device):
    h = hashlib.blake2b()
    for seed in range(1,4):
        for j in (4,3210,STEPS-1):
            data,taps,st = ds.records(seed,j)
            assert data.shape==(MIX,T,2*Q) and (data>=0).all()
            assert st.index.shape==(6*NEW,) and len(set(st.index))==6*NEW
            ink = set(i*T+j for i,j,k in taps)
            assert len(ink)==len(taps)==48 and not ink&set(st.index)
            for i,t,k in taps:
                assert (data[i,t,Q:]==ds.w1.ack).all()
            assert st.active.shape==(120,20)
            assert st.active.any(1).sum()>=40 and st.active.any(1).sum()<=60
    b = ds.batch(table,1,123,h)
    twin = hashlib.blake2b()
    ds.batch(table,1,123,twin)
    assert h.digest()==twin.digest()
    counts = []
    for arm in "CG":
        net,prior = build(arm+"1",c,device)
        loss = objective(net,b)
        assert loss.isfinite().all()
        loss.sum().backward()
        for k,p in net.named_parameters():
            if p.requires_grad:
                assert p.grad is not None and p.grad.isfinite().all(),k
                assert p.grad.abs().max()>0,k
            else:
                assert p.grad is None,k
        counts.append((count(net),sum(p.numel() for p in net.parameters())))
        assert counts[-1][1]==prior["total"]
        with torch.inference_mode():
            net.eval()
            session = Session(net,c)
            turn,look,aim,call,page = path(net,b,session.fixed,True)
            # The last four synthetic conversations contain 24 screens.
            # Batched computation must match online computation at every turn.
            idx = torch.arange(MIX-4,MIX,device=device)
            states = net.start(4)
            at = {int(v):k for k,v in enumerate(b.index.tolist())}
            blank = b.frames.new_zeros(16384,3)
            for j in range(T):
                columns = range((MIX-4)*T+j,MIX*T+j,T)
                frame = torch.stack([b.frames[at[v]] if v in at else blank for v in columns])
                t,eye = net.listen_once(b.terms[idx,j:j+1,:Q],states,frame,session.fixed,
                                        session.command_fixed,session.ink_fixed)
                states = t.state
                s = idx*T+j
                torch.testing.assert_close(t.context,turn.context[s],atol=.0015,rtol=.0015)
                torch.testing.assert_close(t.spelling,turn.spelling[s],atol=.0015,rtol=.0015)
                assert torch.equal(states.link,(call[s]>0).float())
                predicted = net.ink.paint(aim[s]).reshape(4,-1,4)[:,:,:2]
                torch.testing.assert_close(states.program[:,:,:2],predicted,atol=.0015,rtol=.0015)
                for i,v in enumerate(columns):
                    if v in at:
                        torch.testing.assert_close(eye.point[i],look.point[at[v]],atol=.002,rtol=.0005)
            torch.testing.assert_close(states.page,page[idx],atol=.0015,rtol=.0015)
        print(arm,counts[-1],"practice alignment, gradients and frozen parts verified")
    assert all(abs(v/w-1)<.01 for v,w in zip(*counts))
    if device=="cuda":
        print("Peak allocated MB",round(torch.cuda.max_memory_allocated()/2**20,1))


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs",nargs="+")
    ap.add_argument("--device",default="cuda")
    args = ap.parse_args()
    setup(args.device)
    if args.device=="cuda":
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    d = load_json(WORK/"practice.json")
    c = Spoken(d)
    ds = PracticeMix(d,c,args.device)
    table = torch.tensor(c.points(),device=args.device)
    if args.runs==["check"]:
        check(ds,table,c,args.device)
    else:
        for who in args.runs:
            assert who in [a+b for a in "CG" for b in "123"]
            fit(who,c,ds,table,args.device)
