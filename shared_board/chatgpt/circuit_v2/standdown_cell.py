"""STANDDOWN. A causal read of withdrawal at the current word on the existing reader."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from quilt_cell import Gate as Base,nn,torch,F,WIDTH,PARAMETERS
from standdown_cases import FIT,MORE
EXTRA={k:w+1 for k,w in WIDTH.items()}
MAXIMUM=12.
GAIN=4.


class Gate(Base):
    def __init__(self,k,course):
        super().__init__(k)
        assert course in FIT
        self.course=course
        self.enabled=True
        self.use=nn.Linear(WIDTH[k],1)
        nn.init.zeros_(self.use.weight);nn.init.zeros_(self.use.bias)
        assert sum(p.numel()for p in self.parameters())==PARAMETERS[k]+EXTRA[k]

    def inherit(self,base):
        missing,unused=self.load_state_dict(base.state_dict(),strict=False)
        assert set(missing)=={"use.weight","use.bias"}and not unused
        return self

    def decide(self,x,valid,broadcast=False):
        # Reuse the actual forward sweep. No second source, parsing or splitting.
        collect=[]
        def take(_,args,y):collect.append(y)
        hook=self.left.register_forward_hook(take)
        try:action,sites=super().forward(x,valid,broadcast)
        finally:hook.remove()
        forward,=collect
        voltage=self.use(forward).squeeze(-1)
        last=voltage.gather(1,valid.sum(1,True)-1)
        change=MAXIMUM*torch.tanh(last*GAIN/MAXIMUM)
        if self.enabled:action=torch.cat((action[:,:1],action[:,1:2]+change,action[:,2:]),1)
        return action,sites,voltage

    def forward(self,x,valid,broadcast=False):
        return self.decide(x,valid,broadcast)[:2]


def teach(cue,marks,course):
    assert course in FIT
    positions,target=marks
    assert positions.shape==target.shape==(MORE,3)
    if course=="end":
        positions=positions[:,-1:].expand_as(positions)
        target=target[:,-1:].expand_as(target)
    signs=cue[-MORE:].gather(1,positions)
    return F.binary_cross_entropy_with_logits(signs,target),int(((signs>0)==target).sum())


def update(model,opt,data):
    obs,y,z,probe,yes,mask,marks=data
    opt.zero_grad(set_to_none=True)
    action,site,voltage=model.decide(*obs)
    strength=model.quality(probe)
    readout=F.cross_entropy(action,y)
    focus=F.cross_entropy(site,z,ignore_index=-1)
    end=F.binary_cross_entropy_with_logits(strength[mask],yes[mask])
    extra,n=teach(voltage,marks,model.course)
    loss=readout+focus+end+extra
    assert loss.isfinite()
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True,foreach=False)
    opt.step()
    return dict(loss=float(loss.detach()),norm=float(norm),ok=int((action.argmax(1)==y).sum()),
                seen=int(obs[1].sum()),padded=obs[1].numel(),addresses=int((site.argmax(1)==z).sum()),
                active=int(z.ge(0).sum()),checks=int(mask.sum()),ends=int((((strength>0)==yes)&mask).sum()),
                local=float(extra.detach()),bound=n,read=float(model.use.weight.detach().norm()))


def check():
    torch.manual_seed(967391)
    for kind in ("rc","gru"):
        old=Base(kind)
        with torch.no_grad():
            for p in old.parameters():p.normal_(0.,.04)
        use=Gate(kind,"history").inherit(old)
        x=torch.randn(10,21,40)
        ok=torch.arange(21)[None,:]<torch.arange(9,19)[:,None]
        ref,words=old(x,ok)
        actual,focus=use(x,ok)
        assert torch.equal(actual,ref)and torch.equal(focus,words)
        actual[:,1].sum().backward()
        assert use.use.weight.grad.abs().sum()>0
        nn.init.normal_(use.use.weight,std=.7)
        action,site,live=use.decide(x,ok)
        assert torch.equal(words,site)
        assert (action[:,1]!=ref[:,1]).any()and (action-ref).abs().max()<=12.001
        assert torch.equal(action[:,2:],ref[:,2:])and torch.equal(action[:,0],ref[:,0])
        alt=x.clone()
        alt[:,7:]+=3
        assert torch.equal(live[:,:7],use.decide(alt,ok)[2][:,:7])
        use.enabled=False
        assert torch.equal(use(x,ok)[0],ref)
        # Earlier targets distinguish the courses while the final decision is fixed.
        positions=torch.tensor([[1,3,6]]*MORE)
        cue=torch.randn(MORE,7,requires_grad=True)
        parts=torch.ones(MORE,3)
        other=parts.clone()
        other[:,1]=0.
        for mode in FIT:
            loss,_=teach(cue,(positions,parts),mode)
            changed,_=teach(cue,(positions,other),mode)
            grad=torch.autograd.grad(loss,cue)[0]
            assert bool(grad[:,1].any())==bool(grad[:,3].any())==(mode=="history")
            assert bool(loss==changed)==(mode=="end")
            assert grad[:,6].abs().min()>0.
    print("STANDDOWN parity, intervention, prefixes and teacher timing verified")


if __name__=="__main__":check()
