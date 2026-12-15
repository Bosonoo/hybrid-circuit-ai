"""O1. Train the page and placement couplings, with the old tensors frozen."""
import argparse
from pathlib import Path
import hashlib
import math
import sys
import time

import torch
import torch.nn.functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))

from spatial_model import base,LayoutStream,Spatial
from layout import Signals,Physical,WIDTH
from spatial_lesson import Studio,B,T,H,D,S
from spatial_book import APPROACH,STROKE
from lessons import WORK,load_json,save_json,Q
from project import Spoken
from train import setup,clock,put
from assemble import digest
from pulse import count

STEPS = 8400


@torch.no_grad()
def source(net,q,fixed):
    n,t = q.shape[:2]
    st = net.hear(q,weights=fixed)
    index = q[...,0].long()
    wire = net.wires(index).tanh()
    total = (wire.sum(-2)/index.ne(0).sum(-1,keepdim=True).clamp_min(1).sqrt()).tanh()
    h = st.context.reshape(n,t,-1)
    z = net.command(torch.cat((.45*h,total,total),-1))[0].flatten(0,1)
    drive = net.to_hand(z)
    context = net.voice(st.context,z,net.hand.sense(None,drive).appearance)
    raw = net.original(q.flatten(0,1),context)
    r = net.relations(wire,q,net.pos,st.context[:,:net.widths[1]])
    return st,context.reshape(n,t,-1),raw,r


def pipeline(net,x,fixed,hard=False):
    # Blank paper, as for the first message at inference. Spoken and
    # sensory history cannot depend on a future frame or the hand.
    q = x[:,:,:Q]
    n,t = q.shape[:2]
    original,context,raw,r = source(net,q,fixed)
    letters = net.ink.letters(q.flatten(0,1)[...,2:].long()).flatten(-2)
    info = net.layout.sense(raw,letters,net.pos)
    page = net.start(n).page
    past,steps = [],[]
    def at(series,k):
        return tuple(m[k::t] for m in series)
    for k in range(t):
        aim,call,voice,edited = net.edit(at(raw,k),context[:,k:k+1],page)
        voice = torch.lerp(voice,r.voice[k::t],r.amount[k::t])
        drive = ((call>0)&(r.amount[k::t]<.5)).float()
        past.append((aim,drive,voice))
        result = net.layout.combine(Signals(*at(info,k)),edited,page,net.ink,hard)
        steps.append(result)
        page = result.page
    cat = lambda x:torch.stack(x,1).flatten(0,1)
    old,first,sound = map(cat,zip(*past))
    work = Physical(*map(cat,zip(*steps)))
    if hard:
        use = (work.choice>0).float()
        active = (work.draw>0).float()
    else:
        use = (2.*work.choice).sigmoid()
        active = (2.*work.draw).sigmoid()
    desire = torch.lerp(first,active,use)
    spoken = torch.lerp(sound,work.context,use)
    return original._replace(context=spoken),work,desire,old,use

def objective(net,b,penalty=None):
    data,tap,want,xy,pen,first,old_signal = b
    fixed = net.physical()
    t,y,switch,old,use = pipeline(net,data,fixed)
    row = torch.arange(B,device=want.device)*T+tap
    gold = data[:,:,Q:].flatten(0,1)
    nll = -(net.logprob(t,gold,fixed)*gold[...,0].ne(0)).sum(1)
    # Marginal command to draw or stay up. There is no target for
    # the mixing gate. A small uniform penalty discourages replacing
    # the original output when it already meets the task.
    gate = F.binary_cross_entropy(switch.flatten(),want.flatten(),reduction="none")
    text = .42*nll.mean()+.6*nll[row].mean()
    active = gate.mean()+.7*gate[row].mean()
    # Demonstrations give only whole trajectories and active/contact.
    v = row[:H]
    act = pen[...,0]
    err = y.xy[v]-xy
    squared = err.square().mean(-1)
    score = (squared*act).sum()/act.sum()
    first_point = (squared[:,:,APPROACH]*act[:,:,APPROACH]).sum()/act[:,:,APPROACH].sum()
    speed = (err.diff(dim=2).square().mean(-1)*act[:,:,1:]).sum()/act[:,:,1:].sum()
    curves = 105.*score+34.*(1.e-12+(squared.square()*act).sum()/act.sum()).sqrt()+70.*first_point+16.*speed
    previous = net.ink.paint(old[v]).view(len(v),-1,4)[:,:WIDTH,:2].reshape_as(xy)
    shown = torch.lerp(previous,y.xy[v],use[v,None,None])
    curves += 40.*((shown-xy).square().mean(-1)*act).sum()/act.sum()
    contact = F.binary_cross_entropy_with_logits(y.marks[v],pen)
    # Protect the early portion of a complete older scene. Use the
    # same demonstrated trajectories and timing as in I1R.
    z = row[-12:-4]
    initial = net.ink.paint(old[z]).reshape(len(z),-1,4)[:,:WIDTH]
    replacement = torch.cat((y.xy[z],y.marks[z]),-1).flatten(1,2)
    older = torch.lerp(initial,replacement,use[z,:,None])
    protect = 60.*(older[:,:,:2]-first).square().mean()
    protect += F.binary_cross_entropy_with_logits(older[:,:,2:],old_signal[None].expand(len(z),-1,-1))
    cost = .04*use.mean() if penalty is None else penalty(y.choice)
    return torch.stack((text,4.*active,curves,2.*contact,protect,cost))

def start(name,c,source,device):
    return base(name,c,device,source)


def fit(name,c,ds,device,source,prefix="O1",steps=STEPS,builder=start,
        task=objective,rate=.0026):
    seed = int(name[1])
    stem = prefix+"_"+name
    if (WORK/f"{stem}.pt").exists():
        print(stem,"already trained")
        return
    net,info = builder(name,c,source,device)
    assert all(p.requires_grad==k.startswith("layout.") for k,p in net.named_parameters())
    net.train()
    prior = digest({k:v for k,v in net.state_dict().items() if not k.startswith("layout.")})
    resumed = info["total"]==sum(p.numel() for p in net.parameters())
    parent = info["model_hash"] if resumed else prior
    record = dict(started=clock(),name=name,parent=info["practice"],model_parent=parent,
                  previous=source,total=sum(p.numel() for p in net.parameters()),trainable=count(net),
                  state=sum(v.numel() for v in net.start(1)),updates=0,milestones=[])
    assert info["state"]==record["state"]
    assert info["total"]+(0 if resumed else count(net))==record["total"]
    if "model_hash" in info:
        assert parent==info["model_hash"]
    print(clock(),stem,record["trainable"],flush=True)
    groups = {}
    for k,p in net.layout.named_parameters():
        factor = 4. if k.endswith((".logit_g",".pair",".rest")) else 1.
        groups.setdefault(factor,[]).append(p)
    opt = torch.optim.AdamW([dict(scale=k,params=v) for k,v in groups.items()],lr=rate,
                            fused=device=="cuda",weight_decay=.001)
    h = hashlib.blake2b(digest_size=12)
    stamp = time.perf_counter()
    acc = 0.
    for j in range(steps):
        lr = rate*min(1.,(j+1)/175.)*(.025+.4875*(1.+math.cos(math.pi*j/steps)))
        for group in opt.param_groups:
            group["lr"] = group["scale"]*lr
        opt.zero_grad(set_to_none=True)
        terms = task(net,ds.batch(j,seed,h))
        terms.sum().backward()
        torch.nn.utils.clip_grad_norm_(net.layout.parameters(),1.5)
        opt.step()
        acc = acc+terms.detach()
        if (j+1)%300==0:
            stats = (acc/300.).tolist()
            assert all(map(math.isfinite,stats))
            record.update(ended=clock(),updates=j+1,elapsed=round(time.perf_counter()-stamp,3),
                          practice=h.hexdigest())
            record["milestones"].append(dict(step=j+1,loss=[round(x,8) for x in stats]))
            acc = 0.
            if j+1==steps:
                params = net.state_dict()
                assert digest({k:v for k,v in params.items() if not k.startswith("layout.")})==prior
                record["model_hash"] = digest(params)
                put(net,stem,record)
            save_json(WORK/f"{stem}_train.json",record)
            print(clock(),stem,j+1,flush=True)


def check_fixture(name,c,source,device):
    # Exercise the layer with early fixtures without using or scoring
    # any reserved stories. Only this preflight permits missing weights.
    raw = torch.load(WORK/f"{source}_{name}.pt",weights_only=True,map_location="cpu")
    net = Spatial(name[0],c,int(name[1]))
    result = net.load_state_dict(raw["model"],strict=False)
    assert not result.unexpected_keys and all(k.startswith(("layout.","relations.")) for k in result.missing_keys)
    return net.to(device),raw["meta"]


def check(c,ds,device,source,builder=start,session=LayoutStream,task=objective):
    for s in (1,2,3):
        for j in (3,617,2301,6517):
            h,k = [hashlib.blake2b() for i in range(2)]
            sample = ds.batch(j,s,h)
            ds.batch(j,s,k)
            assert h.hexdigest()==k.hexdigest()
            assert sample[0].shape[:3]==(B,T,32)
            assert sample[2].sum()==H+8
            assert sample[4][...,1].sum()==(H*2-S)*(STROKE-APPROACH)
            rows,dest,old,shapes,where = ds.rows(j,s)
            for i in range(H):
                assert (rows[i,dest[i],Q:]==ds.ack).all()
                if i>=D:
                    assert dest[i]>=3
    sizes = []
    for code in "CG":
        net,prior = builder(code+"1",c,source,device)
        sizes.append((count(net),sum(v.numel() for v in net.parameters())))
        net.train()
        v = task(net,sample)
        assert v.isfinite().all()
        v.sum().backward()
        for k,p in net.named_parameters():
            if k.startswith("layout."):
                assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().max()>0,k
            else:
                assert not p.requires_grad and p.grad is None,k
        with torch.inference_mode():
            agent = session(net.eval(),c)
            x = sample[0]
            word,work,active,old,use = pipeline(net,x,agent.fixed,True)
            ids = torch.tensor([0,9,18,24,41,49,56,61,67,73,80,88,94,99,103],device=device)
            st = net.start(len(ids))
            for j in range(T):
                shared = ids*T+j
                online,_ = net.listen_once(x[ids,j:j+1,:Q],st,None,agent.fixed,agent.command_fixed,
                                          agent.ink_fixed,None,None,agent.params,agent.layout)
                st = online.state
                assert torch.equal(st.link,active[shared])
                oldxy = net.ink.paint(old[shared]).reshape(len(ids),-1,4)[:,:WIDTH,:2]
                command = torch.where(use[shared,:,None]>0,work.xy[shared].flatten(1,2),oldxy)
                for a,b in ((online.context,word.context[shared]),(online.spelling,word.spelling[shared]),
                            (st.page,work.page[shared]),(st.program[:,:WIDTH,:2],command)):
                    torch.testing.assert_close(a,b,atol=.0015,rtol=.001)
        print(code,sizes[-1],"frozen parent and online agreement")
    assert all(abs(a/b-1.)<.01 for a,b in zip(*sizes))
    if device=="cuda":
        print("Peak MB",round(torch.cuda.max_memory_allocated()/2**20))


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("names",nargs="+")
    ap.add_argument("--device",default="cuda")
    ap.add_argument("--source",default="Q1R")
    args = ap.parse_args()
    setup(args.device)
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    d = load_json(WORK/"practice.json")
    c = Spoken(d)
    examples = Studio(d,c,args.device)
    if args.names==["check"]:
        check(c,examples,args.device,args.source)
    elif args.names==["fixture"]:
        check(c,examples,args.device,"I1",check_fixture)
    else:
        for name in args.names:
            assert name in [a+s for a in "CG" for s in "123"]
            fit(name,c,examples,args.device,args.source)
