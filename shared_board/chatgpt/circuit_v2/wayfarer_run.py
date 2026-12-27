"""WAYFARER. One live model. Train on two independent sets of reset histories.
No fourth-wall labels, output selection, teacher or branch at inference.
"""
import math,sys,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import crosstown_run as original
from crosstown_run import k,c,w,torch,SAVES,LIMIT,Safety,put
from wayfarer_shift import schedule as ordering
STIMULUS="f46b1463fd2fa608231b17a002a19792de5ca6a75646b82466c47c7ccd6b40ee"
from torch.nn import functional as F

ARMS=("single","varied","anchor","combined")
EVERY=2
COOL=20000
END=k.END
TOOLS=("grover_cases","tramline_cases","crosstown_core","crosstown_run","crosstown_fit",
       "wayfarer_run","wayfarer_fit","wayfarer_shift")


def schedule(j):
    assert 1<=j<=END
    return k.LR*(.05+.95*.5*(1+math.cos(math.pi*max(0.,(j-COOL)/(END-COOL)))))


def place(home,i,arm):
    assert i in (1,2,3) and arm in ARMS
    assert not any((p/".git").exists() for p in (home,*home.parents))
    out=home/f"v2wayfarer{i}"/arm
    out.mkdir(parents=True,exist_ok=True)
    return out


def review_position(j):
    return (j//EVERY-1)%w.STEPS if j%EVERY==0 else -1


class Course(k.Course):
    def __init__(self,root,raw,seed,arm):
        assert arm in ARMS
        super().__init__(root,raw,seed,"open")
        self.arm=arm
        self.beta=.50 if arm in ("anchor","combined")else .05
        self.origin=0.
        assert raw["forms"]==24 and raw["length"]==14
        self.vary=arm in ("varied","combined")
        self.forms=torch.tensor(raw["varied"],device="cuda")
        assert self.forms.shape==(24,300,14)
        assert torch.equal(self.forms[0,:,-10:],self.x[0]) and not self.forms[0,:,:4].any()
        plans=ordering(seed)
        self.plan=c.c.seal(plans)
        self.order=torch.tensor(plans,device="cuda").view(48,300)
        if not self.vary:self.order.zero_()
        self.question=self.forms[self.order,torch.arange(300,device="cuda")[None]]
        assert self.question.shape==(48,300,14)
        self.lesson=torch.cat((self.question[0],self.gold[:,:1]),1)
        self.center=[p.detach().clone() for p in self.part]
        assert self.count==sum(p.numel() for p in self.center)==w.AMOUNT
        self.old_x,self.old_y=w.stream(root,"aligned","cuda")
        self.rx=self.old_x[0].clone()
        self.ry=self.old_y[0].clone()
        self.tally=(self.old_y!=-100).sum((1,2)).tolist()
        self.labels=sum(self.tally[review_position(j)] for j in range(EVERY,END+1,EVERY))
        self.examples={n:w.digest(root/(n+".i16")) for n in ("aligned","supervision")}
        self.step_number=0

    @torch.no_grad()
    def causal(self):
        z=self.forward(self.lesson)
        v=self.lesson.clone()
        v[:,-1]=torch.roll(v[:,-1],1)
        alt=self.forward(v)
        assert torch.equal(z[:,:-1],alt[:,:-1]) and not torch.equal(z[:,-1],alt[:,-1])
        plain=self.forward(self.lesson[:,:-1].contiguous())[:,-1]
        return dict(logits=k.piece(z),alt=k.piece(alt),prefix_gap=float((z[:,-2]-plain).abs().max()),
                    disagreement=int((z[:,-2].argmax(-1)!=plain.argmax(-1)).sum()))

    def gradients(self):
        # Delay clipping until both gradients have been combined.
        z=self.forward(self.lesson)[:,-2:]
        risk=F.cross_entropy(z.reshape(-1,4096),self.gold.flatten())
        risk.backward()
        station=z[:,0].detach()
        target=station.gather(1,self.gold[:,:1])
        exact=(((target-station).abs()<=1.e-6).sum(1)==1)&(target[:,0]==station.max(1).values)
        return torch.stack((risk.detach(),risk.new_zeros(()),exact.sum().float()))

    def review(self):
        logit=self.forward(self.rx)
        individual=F.cross_entropy(logit.flatten(0,1),self.ry.flatten(),reduction="none",
                                   ignore_index=-100).view_as(self.ry)
        denom=(self.ry!=-100).sum(1)
        cost=(individual.sum(1)/denom).mean()
        pack=torch.autograd.grad(cost,self.part)
        return cost.detach(),list(pack)

    def compile(self):
        super().compile()
        # Autograd.grad leaves route gradients untouched. A distinct capture
        # allows an ordinary update to omit the auxiliary forward pass entirely.
        self.stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(self.stream):
            for _ in range(3):
                loss,grad=self.review()
                del loss,grad
        torch.cuda.current_stream().wait_stream(self.stream)
        torch.cuda.synchronize()
        self.auxgraph=torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.auxgraph,stream=self.stream):
            self.auxloss,self.auxgrad=self.review()
        self.auxgraph.replay()
        torch.cuda.synchronize()
        assert all(v.grad is g for v,g in zip(self.part,self.refs,strict=True))
        assert all(q.shape==g.shape and q.data_ptr()!=g.data_ptr()
                   for q,g in zip(self.auxgrad,self.refs,strict=True))

    def check_graph(self,audit):
        assert super().check_graph(audit)
        check=self.check_auxiliary()
        if "auxiliary" in audit:
            assert check==audit["auxiliary"]
        else:
            audit["auxiliary"]=check
        return True

    def check_auxiliary(self):
        raw,grad=self.review()
        assert torch.isfinite(raw) and torch.equal(raw,self.auxloss)
        assert all(torch.equal(x,y) for x,y in zip(grad,self.auxgrad,strict=True))
        stats=dict(loss=float(raw),count=self.tally[0],
                   gradients=w.stamp([k.piece(p) for p in grad]))
        assert all(torch.isfinite(g).all() for g in grad)
        # Even after changing every rehearsal target, all ordinary unlabelled
        # forward logits stay fixed. The cost should change.
        base=k.piece(self.forward(self.rx).detach())
        self.ry.copy_(torch.roll(self.old_y[0],1,0))
        self.auxgraph.replay()
        assert not torch.equal(raw,self.auxloss)
        assert base==k.piece(self.forward(self.rx).detach())
        self.ry.copy_(self.old_y[0])
        self.auxgraph.replay()
        assert torch.equal(raw,self.auxloss)
        stats["logits"]=base
        return stats

    def step(self):
        self.step_number+=1
        j=self.step_number
        rate=schedule(j)
        index=review_position(j)
        for group in self.opt.param_groups:
            group["lr"]=rate
        self.lesson[:,:-1].copy_(self.question[(j-1)%48])
        self.graph.replay()
        assert all(p.grad is r for p,r in zip(self.part,self.refs,strict=True))
        risk=self.stats[0]
        if index>=0:
            self.rx.copy_(self.old_x[index])
            self.ry.copy_(self.old_y[index])
            self.auxgraph.replay()
            torch._foreach_lerp_(self.refs,self.auxgrad,self.beta)
            risk=risk.lerp(self.auxloss,self.beta)
        norm=torch.nn.utils.clip_grad_norm_(self.part,1.,foreach=True,error_if_nonfinite=False)
        self.opt.step()
        with torch.no_grad():
            # AdamW has already subtracted lr*2*W. Move the centre at the
            # identical rate. This is independent of Adam's moment estimates.
            torch._foreach_add_(self.part,self.center,alpha=rate*2*self.origin)
        return torch.stack((risk,norm,self.stats[2]))


def prepare(inputs,seed,arm):
    if sys.platform=="win32":
        import quickstep
        quickstep.enable()
    if (inputs/"stimulus.json").exists():
        raw=w.read(inputs/"stimulus.json")
    else:
        import worldschool_balance as b
        from wayfarer_words import make
        raw=make(b.encoder(inputs))
    assert c.c.seal(raw)==STIMULUS
    return Course(inputs/f"v2seafoldcourse{seed}",raw,seed,arm)


def recipe(job):
    cfg=original.recipe(job)
    cfg["scripts"].update({key:w.digest(Path(__file__).with_name(key+".py")) for key in TOOLS})
    cfg.update(course=STIMULUS,forms=24 if job.vary else 1,plan=job.plan,length=14,
               cool=COOL,final=schedule(END),beta=job.beta,center=job.origin,
               every=EVERY,review=job.examples,review_labels=job.labels,
               turns=END//EVERY,review_cases=w.BATCH*END//EVERY,center_bytes=w.AMOUNT*4)
    return cfg


def pilot(inputs,home,seed,arm):
    d=place(home,seed,arm)
    cool=Safety(home)
    torch.cuda.reset_peak_memory_stats()
    obj=prepare(inputs,seed,arm)
    cfg=recipe(obj)
    path=d/"pilot.json"
    if not path.exists():
        result=original.pilot(obj,cool)
        assert obj.step_number==200
        result.update(reviews=obj.step_number//EVERY)
        put(path,dict(config=cfg,**result))
    z=w.read(path)
    assert z["config"]==cfg
    print("WAYFARER",seed,arm,"pilot",z["permit"],round(z["seconds"],2),z["projection"],z["peak"],flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    assert sys.argv[5]=="pilot"
    pilot(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),sys.argv[4])
