"""QUICKCLASS. Replay only fixed tensor work. The objective and Adam remain dynamic.

Cold time and numerical equivalence use the real pinned training program and
uninterrupted traces. No weights are saved from the benchmarking copies.
"""
import gc
import math
import time
import statistics
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import blueleaf_train as p
from blueleaf_train import torch,F,guard,fast,w,t

REFERENCE=p.tick
N=64
SPLIT="instruction_following"


def moving(carry):
    return tuple(tuple(x.clone()for x in layer)for layer in carry)


def transfer(fixed,new):
    for x,y in zip(fixed,new,strict=True):
        for a,b in zip(x,y,strict=True):
            assert a.shape==b.shape and a.dtype==b.dtype
            a.copy_(b)


def objective(total,counts,labels):
    source=total[:10].sum()/labels
    rehearsal=(total[10:]/counts[10:]).mean()
    risk=source*p.MIX+rehearsal*(1-p.MIX)
    return source,rehearsal,risk


class Runner:
    def __init__(self,net,part,opt,state,x,y,labels):
        self.net,self.part,self.opt=net,part,opt
        self.x,self.y=x.clone(),y.clone()
        self.carry=moving(state)
        self.labels=labels
        self.forward=torch.cuda.CUDAGraph()
        self.backward=torch.cuda.CUDAGraph()
        self.stream=torch.cuda.Stream()
        self.target=torch.empty(12,device="cuda")
        assert x.shape==y.shape==(12,256)
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            for _ in range(3):
                opt.zero_grad(set_to_none=True)
                z,counts,_=self.fwd()
                objective(z,counts,labels)[2].backward()
                torch.nn.utils.clip_grad_norm_(part.parameters(),1.,foreach=False,error_if_nonfinite=True)
            del z,counts
        torch.cuda.current_stream().wait_stream(self.stream)
        torch.cuda.synchronize()
        opt.zero_grad(set_to_none=True)
        self.target.fill_(0.1)
        # Keep the original scalar division by an integer number of active
        # examples. Its derivative is evaluated afresh between both graphs.
        with torch.cuda.graph(self.forward,stream=self.stream):
            z,self.counts,self.tail=self.fwd()
        self.values=z.detach()
        with torch.cuda.graph(self.backward,stream=self.stream,pool=self.forward.pool()):
            z.backward(self.target)
            self.norm=torch.nn.utils.clip_grad_norm_(part.parameters(),1.,foreach=False,error_if_nonfinite=False)
        self.grads=[v.grad for v in part.parameters()]
        assert any(x is not None for x in self.grads)
        assert all(v.grad is None for v in net.parameters()if not v.requires_grad)

    def fwd(self):
        with torch.autocast("cuda",dtype=torch.bfloat16):
            out,state=self.net(self.x,self.carry)
        counts=self.y.ne(-100).sum(1)
        cost=F.cross_entropy(out.float().flatten(0,1),self.y.flatten(),reduction="none",ignore_index=-100)
        return cost.view_as(self.y).sum(1),counts,p.detach(state)

    def tick(self,carry,x,y,n,u,end,labels):
        j=u+1
        lr=min(1.,j/50)*(p.FLOOR+(p.STEP-p.FLOOR)*.5*(1+math.cos(math.pi*max(0.,(n-50)/(end-50)))))
        self.opt.param_groups[0]["lr"]=lr
        self.x.copy_(x)
        self.y.copy_(y)
        transfer(self.carry,carry)
        self.forward.replay()
        totals=self.values.detach().requires_grad_(True)
        source,rehearsal,risk=objective(totals,self.counts,labels)
        self.target.copy_(torch.autograd.grad(risk,totals)[0])
        a,c,e=torch.stack((risk.detach(),source.detach(),rehearsal.detach())).cpu().tolist()
        old=int(self.counts[10:].sum())
        self.backward.replay()
        g=float(self.norm)
        assert all(math.isfinite(x)for x in (a,c,e,g))
        for v,s in zip(self.part.parameters(),self.grads,strict=True):
            if v.grad is not s:v.grad=s
        if j in (1,100,101,110)or j%p.BLOCK==0:
            assert all(any(q.grad is not None and q.grad.abs().max().item()>0 for q in layer.parameters())
                       for layer in self.part.children())
        self.opt.step()
        rec=dict(window=n,step=j,labels=labels,loss=a,source=c,rehearsal=e,norm=g,rate=lr,old_labels=old)
        state=moving(self.tail)
        if 100<=j<=110 or j==1:rec["proof"]=p.proof(self.part,self.opt,state)
        return rec,state


class Engine:
    def __init__(self):
        self.runner=None
        self.cold=0.
        self.count=0

    def tick(self,net,part,opt,state,x,y,n,u,end,labels):
        if not labels:return REFERENCE(net,part,opt,state,x,y,n,u,end,labels)
        if self.runner is None:
            start=time.monotonic()
            self.runner=Runner(net,part,opt,state,x,y,labels)
            torch.cuda.synchronize()
            self.cold=time.monotonic()-start
        assert self.runner.net is net and self.runner.part is part and self.runner.opt is opt
        self.count+=1
        return self.runner.tick(state,x,y,n,u,end,labels)


def bench(private,home,seed,mode):
    assert mode in ("check","end")
    start=time.monotonic()
    root=p.here(home,seed,SPLIT)
    initial=w.read(root/"start.json")
    meta=initial["meta"]
    target=root/("timed.json"if mode=="check"else "fullspeed.json")
    script=w.digest(Path(__file__))
    if target.exists():
        assert w.read(target)["script"]==script
        print("already verified",seed,mode)
        return
    net,part,fixed=t.base(home,seed)
    fast.enable()
    source,dev,rehearsal,back=p.material(private,home,seed,SPLIT)
    assert meta==p.specification(home,seed,SPLIT,fixed,back)
    end=source.windows
    net.train()
    records={}
    files={}
    for f in sorted(root.glob("record*.json"),key=lambda f:int(f.stem[6:])):
        v=w.read(f)
        if v["step"]in (100,1000):
            records[v["step"]]=v
            files[v["step"]]=w.digest(f)
    prev,goal=records[100],records[1000]
    assert goal["prior"]==files[100] and prev["proof"]
    start_at=prev["window"]
    dt=[]
    if mode=="end":order=[True]
    else:order=[seed==2,seed!=2]
    modes=[]
    for accelerate in order:
        opt=torch.optim.Adam(part.parameters(),lr=p.STEP,foreach=False)
        state=p.resume(root,start_at,meta,net,part,opt)
        runner=Engine()
        one=runner.tick if accelerate else REFERENCE
        measurements=[]
        temperatures=[]
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        n,j=start_at,100
        finish=100+N if mode=="check"else 1000
        while j<finish:
            temperatures.append(guard(home))
            count=min(25,goal["window"]-n)
            assert count>0
            x,y,sizes=p.chunks(source,rehearsal,n,j,count)
            for z,labels in enumerate(sizes):
                torch.cuda.synchronize()
                before=time.monotonic()
                receipt,state=one(net,part,opt,state,x[z],y[z],n+1,j,end,labels)
                torch.cuda.synchronize()
                duration=time.monotonic()-before
                orig=goal["history"][n-start_at]
                if receipt!=orig:
                    raise ValueError((seed,n+1,{k:(receipt.get(k),v)for k,v in orig.items()if receipt.get(k)!=v}))
                n+=1
                j=receipt["step"]
                if labels:measurements.append(duration)
                if j==finish:break
            if mode=="end"and j%100==0:print("QUICKCLASS",seed,j,temperatures[-1],flush=True)
        digest=p.proof(part,opt,state)
        if mode=="end":
            assert digest==goal["proof"]and w.flat(net)==goal["writer"]and n==goal["window"]
        assert len(measurements)==finish-100 and w.flat(net,part)==fixed
        peak=torch.cuda.max_memory_allocated()
        modes.append(dict(accelerated=accelerate,compiled=runner.cold,training=measurements,
                          calls=runner.count,peak=peak,median=statistics.median(measurements[10:]),
                          elapsed=sum(measurements[10:]),proof=digest,temp=max(temperatures)))
        print("QUICKCLASS",seed,mode,accelerate,runner.cold,peak,modes[-1]["median"],flush=True)
        del runner,one,opt
    assert len({q["proof"]for q in modes})==1
    receipt=dict(seed=seed,source=files[100],ending=files[1000],script=script,mode=mode,results=modes,
                 elapsed=time.monotonic()-start,config=w.stamp(meta))
    if mode=="check":
        slow,quick=sorted(modes,key=lambda q:q["accelerated"])
        receipt["saving"]=1.-quick["median"]/slow["median"]
        print("gain",seed,round(receipt["saving"],4),flush=True)
    t.note(target,receipt)


def allow(home):
    values=[]
    for i in range(1,4):
        root=p.here(home,i,SPLIT)
        r=w.read(root/"timed.json")
        assert r["script"]==w.digest(Path(__file__))
        assert r["seed"]==i and len(r["results"])==2
        assert max(z["peak"]for z in r["results"])<6.5*2**30
        values.append(r["saving"])
    assert min(values)>0 and statistics.median(values)>=.10,values
    return values


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    private,home=Path(sys.argv[1]),Path(sys.argv[2])
    if sys.argv[3]=="end":print("approved",allow(home))
    for i in sys.argv[4:]:
        bench(private,home,int(i),sys.argv[3])
        torch.cuda.synchronize()
        gc.collect()
        torch.cuda.empty_cache()
