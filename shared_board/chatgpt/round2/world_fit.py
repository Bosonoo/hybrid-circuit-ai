"""DW1. An identical mixed stream for both designs with one final checkpoint."""
from pathlib import Path
import argparse
import hashlib
import math
import sys
import time
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
from world_circuit import make,size,State
from world_units import A,Q,V,BATCH,POOL,PAIR,NAMES,Codec,Pool
from lessons import WORK,save_json
from cascade_fit import clock,digest

UPDATES = 18000
PEAK = .00185


def loss(net,rows):
    q,y = rows[:,:,:Q],rows[:,:,Q:]
    pred,_ = net(q)
    e = F.cross_entropy(pred.flatten(0,2),y.flatten(),ignore_index=0,reduction="none").view_as(y)
    cost = e.sum(2)
    length = y.ne(0).float().sum(2)
    # All labels are the desired output symbols. Give hard replies more weight.
    weight = .6+1.6*cost.detach()/(1.+cost.detach())
    return (weight*cost/length.clamp_min(1.).sqrt()).sum()/(length>0).float().sum()


def lr(i,n=UPDATES):
    return PEAK*min(1.,(i+1)/350.)*(.025+.4875*(1.+math.cos(math.pi*i/n)))


def engine(net,rows,use_graph):
    # The optional graph repeats only the same forward and backward
    # operations. No update is taken during capture or the warmup.
    def compute():
        net.zero_grad(set_to_none=True)
        obj = loss(net,rows)
        obj.backward()
        return obj.detach()
    if not use_graph:
        def ordinary(x):
            rows.copy_(x)
            return compute()
        return ordinary
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            compute()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        result = compute()
    def step(x):
        rows.copy_(x)
        graph.replay()
        return result
    return step


def validate(device,graph,factory=make,names=("C1","G1")):
    c = Codec()
    pool = Pool(c,1,80)
    h = hashlib.blake2b()
    x = pool.step(7,h,device)
    other = pool.step(88,h,device)
    sizes = []
    for n in names:
        net = factory(n).to(device)
        sizes.append(size(net))
        begin = digest(net.state_dict())
        do = engine(net,x.clone(),graph)
        # Check reuse on a different batch after writing into the gradients.
        do(x)
        torch.nn.utils.clip_grad_norm_(net.parameters(),.1)
        cost = do(other)
        ref = {k:v.grad.clone() for k,v in net.named_parameters()}
        net.zero_grad(set_to_none=True)
        y = loss(net,other)
        y.backward()
        torch.testing.assert_close(y,cost,atol=.0001,rtol=.0001)
        for k,p in net.named_parameters():
            assert p.grad is not None and p.grad.isfinite().all() and p.grad.abs().amax()>0,k
            torch.testing.assert_close(p.grad,ref[k],atol=.0004,rtol=.002)
        assert digest(net.state_dict())==begin
        with torch.inference_mode():
            net.eval()
            z = x[:3,:,:Q]
            params = net.physical()
            whole,state = net(z)
            s = net.rest(3)
            steps = []
            for i in range(z.shape[1]):
                signal,s = net.listen(z[:,i:i+1],s,params)
                steps.append(signal)
            p = net.reply(torch.cat(steps,1),params[2])
            for l,r in zip([whole,*state],[p,*s]):
                torch.testing.assert_close(l,r,atol=.0004,rtol=.002)
            h = net(z[:,:11])[1]
            tail,e = net(z[:,11:],h)
            torch.testing.assert_close(tail,whole[:,11:],atol=.0004,rtol=.002)
            for l,r in zip(state,e):
                torch.testing.assert_close(l,r,atol=.0004,rtol=.002)
            pad = torch.zeros_like(z[:,:2])
            assert all(torch.equal(v,w) for v,w in zip(s,net(pad,s)[1]))
            for cut in ("links","cells","both"):
                v,_ = net(z,cut=cut)
                torch.testing.assert_close(v[:,0],whole[:,0],atol=.0004,rtol=.002)
                if cut=="links" and state.links.numel()==0:
                    assert torch.equal(v,whole)
                else:
                    assert (v[:,1:]-whole[:,1:]).abs().max()>.001
        print(n,size(net),sum(v.numel() for v in net.rest(1)),"online and gradient checks passed",flush=True)
    assert abs(sizes[0]/sizes[1]-1)<.01


def snapshot(t):
    return {k:v.detach().cpu().clone() for k,v in t.items()}


def fit(n,codec,pool,device,use_graph,tag="DW1",steps=UPDATES,factory=make,pulse_rate=1.):
    assert n in getattr(factory,"allowed",NAMES) and pool.seed==int(n[1]) and steps%300==0
    stem = tag+"_"+n
    WORK.mkdir(exist_ok=True,parents=True)
    file = WORK/(stem+".pt")
    record = WORK/(stem+"_train.json")
    assert not file.exists() and not record.exists()
    net = factory(n).to(device).train()
    h = hashlib.blake2b(digest_size=16)
    start = snapshot(net.state_dict())
    meta = dict(tag=tag,name=n,total=size(net),state=sum(a.numel() for a in net.rest(1)),
                model_parent=digest(start),vocabulary=codec.hash,pool=pool.hash,
                practice_count=pool.live,pairs=POOL,batch=BATCH,peak=PEAK,started=clock(),
                graph=use_graph,log=[])
    groups = {}
    for k,p in net.named_parameters():
        scale = 4.4 if k.endswith((".pair",".logit_g",".rest")) else 1.
        if k.startswith("pulsecore."):
            scale = pulse_rate
        groups.setdefault(scale,[]).append(p)
    opt = torch.optim.AdamW([dict(params=v,scale=k) for k,v in groups.items()],
                            lr=PEAK,weight_decay=.0005,fused=device=="cuda")
    # The warmup does not change weights or the stream of practice examples.
    sample = pool.step(0,hashlib.blake2b(),device)
    run = engine(net,sample.clone(),use_graph)
    assert digest(net.state_dict())==meta["model_parent"]
    t = time.perf_counter()
    print(clock(),stem,0,flush=True)
    total = 0.
    for i in range(steps):
        batch = pool.step(i,h,device)
        rate = lr(i,steps)
        for group in opt.param_groups:
            group["lr"] = rate*group["scale"]
        objective = run(batch)
        torch.nn.utils.clip_grad_norm_(net.parameters(),1.25)
        opt.step()
        total = total+objective
        if (i+1)%300==0:
            value = float(total)/300.
            assert math.isfinite(value)
            total = 0.
            meta["log"].append(round(value,9))
            print(clock(),stem,i+1,flush=True)
    assert all(v.isfinite().all() for v in net.parameters())
    with torch.inference_mode():
        # After the final update process that last practice block from
        # rest. No labels enter the forward pass. Only these states are
        # carried into the separate V0 counterfactual.
        net.eval()
        _,s = net(batch[:,:,:Q])
        carry = snapshot(s._asdict())
        last = batch[:,:,:Q].detach().cpu()
    end = snapshot(net.state_dict())
    meta.update(ended=clock(),updates=steps,elapsed=round(time.perf_counter()-t,2),
                practice=h.hexdigest(),model_hash=digest(end),last=digest(dict(last=last))[:32],
                carried=digest(carry)[:32])
    item = dict(meta=meta,model=end,initial=start,last=last,carry=carry,lex=codec.lex)
    torch.save(item,file.with_suffix(".part"))
    file.with_suffix(".part").replace(file)
    save_json(record,meta)


def setup():
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False


if __name__=="__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names",nargs="+",choices=["check"]+list(NAMES))
    p.add_argument("--device",default="cuda",choices=("cuda","cpu"))
    p.add_argument("--plain",action="store_true")
    a = p.parse_args()
    setup()
    graph = not a.plain and a.device=="cuda"
    if a.names==["check"]:
        validate(a.device,graph)
    else:
        c = Codec()
        for n in a.names:
            print(clock(),"DW1",n,"preparing pairs",flush=True)
            fit(n,c,Pool(c,int(n[1])),a.device,graph)
