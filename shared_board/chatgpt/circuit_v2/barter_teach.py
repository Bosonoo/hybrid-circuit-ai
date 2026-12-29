"""BARTER. Shared experience, independent questions and optional training-only exchange."""
from pathlib import Path
import math,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from contextlib import contextmanager
from openhouse_teach import (torch,nn,F,STEPS,exact,vector,u,t,answer,recent,POINTS,fingerprint)
import pairwork_teach as low
from barter_intake import SIZE,expand
from barter_cases import ARMS,RANK

DEPTH=6
RATES=(*low.RATES,.001)
MIX=(.25,.10,.25,.25,.15)
D=640


def orthogonal(x):
    # Twice reorthogonalise a small number of columns. Avoid cuSOLVER
    # workspace choices affecting restarts.
    columns=[]
    for c in x.unbind(1):
        for _ in range(2):
            for b in columns:c=c-b*torch.dot(c,b)
        columns.append(F.normalize(c,dim=0,eps=1.e-8))
    return torch.stack(columns,1)


def replace(h,y,basis):
    assert h.shape==y.shape and h.shape[1]==basis.shape[0]
    with torch.autocast("cuda",enabled=False):
        return h+((y.float()-h.float())@basis@basis.T).to(h.dtype)


def basis(i,number=0):
    rng=torch.Generator(device="cpu").manual_seed(693223+17027*i+10007*number)
    return orthogonal(torch.randn(D,RANK,generator=rng))


class Tuition(nn.Module):
    def __init__(self,i,arm):
        super().__init__()
        assert arm in ARMS
        self.arm=arm
        if arm in ("swap","aux"):
            self.U=nn.Parameter(basis(i))
            if arm=="aux":self.read=nn.Parameter(torch.tensor([.1,-.1,.1,-.1]))
        else:self.register_buffer("U",basis(i))

    def matrix(self):
        return orthogonal(self.U)

    def check(self):
        with torch.no_grad():
            z=self.matrix()
            assert torch.isfinite(z).all()
            assert torch.allclose(z.T@z,torch.eye(RANK,device=z.device),atol=2.e-5,rtol=0)
            return fingerprint(z)


def attach(net,i,arm):
    part,signature=low.attach(net,i)
    tuition=Tuition(i,arm).to(next(part.parameters()).device)
    part.append(tuition)
    return part,signature


def branches(state,n=8):
    if isinstance(state,tuple):return tuple(branches(x,n)for x in state)
    if isinstance(state,list):return [branches(x,n)for x in state]
    assert torch.is_tensor(state)and state.shape[0]==SIZE
    return expand(state,n)


@contextmanager
def intervene(core,tokens,tuition,idx):
    # Capture exactly the first author contact. This hook is never installed
    # during ordinary unaided scoring.
    assert idx.shape==(8,)and tokens.shape[0]==SIZE*8
    count=tokens.eq(2)
    assert torch.equal(count.sum(1),torch.ones(len(tokens),device=tokens.device,dtype=torch.long))
    primary=count.unsqueeze(-1)
    info={}
    def alter(layer,args):
        h,mem,reset=args
        assert not info and h.shape==(*tokens.shape,D)
        with torch.autocast("cuda",enabled=False):
            onset=(h*primary).sum(1).float()
            target=onset.reshape(SIZE,8,D)[:,6:].reshape(SIZE*2,D)
            U=tuition.matrix()
            info["onset"]=target
            info["start"]=onset
            if tuition.arm=="aux":
                info["direction"]=target[::2]@U@tuition.read
            if tuition.arm in ("swap","random"):
                # Involution. No donor identity, quantity, label or direction
                # reaches this branch. Only the exchanged projection does.
                peer=onset.index_select(0,idx)
                v=replace(target,peer,U)
                charge=(v-target).reshape(SIZE,2,D)
                delta=F.pad(charge,(0,0,6,0)).reshape(SIZE*8,1,D)
                info["change"]=charge
                info["post"]=v
                h=h+(delta*primary).to(h.dtype)
            return h,mem,reset
    handle=core.base.layers[DEPTH].register_forward_pre_hook(alter)
    try:yield info
    finally:handle.remove()


def propagate(net,row,half,state=None):
    x,y,g,idx,sig,m,prior,drive,off=row
    current,live,begin=u.emit(x,drive)
    assert torch.equal(y>=0,live) and torch.equal(begin[live]-1,idx[live])
    a,b=torch.where(live)
    req=idx[a,b]
    with t.sim.model.routed(net,"slow"),torch.autocast("cuda",dtype=torch.bfloat16,enabled=half):
        logits,following,v=u.voltage(net.writer,x,current,state)
    raw=logits[a,b].float()
    signals=sig[a,req]
    values=answer(net,x[a,b],v[a,b],prior[a,req],signals,m[a,req])
    inputs=(*values,off[a,req])
    choice=vector(net.treadle,*inputs)
    scores=recent.project(net.relay,choice,raw,signals)
    return ((raw,choice,scores),inputs,signals,(a,b,req,y[a,b],g[a,b])),following


def course(net,tuition,parts,idx,half):
    if tuition.arm=="serial":
        (series,)=parts
        outer,_=propagate(net,series,half)
        return [outer],[outer[3][2]],{}
    first,nexts=parts
    initial,history=propagate(net,first,half)
    joined=branches(history)
    with intervene(net.writer,nexts[0],tuition,idx)as aux:
        decision,_=propagate(net,nexts,half,joined)
    assert aux
    return [initial,decision],[initial[3][2],decision[3][0]%8+1],aux


def term(net,record,analyze=False):
    (raw,choice,scores),inputs,sig,(a,b,req,target,route)=record
    losses=sum(scale*F.cross_entropy(x,y,reduction="none")for scale,x,y in
               ((1.,scores,target),(.35,raw,target),(.70,choice,route)))
    with torch.no_grad():
        gap=0.
        cuts=0
        if analyze:
            strict=exact(net.treadle,*inputs)
            precise=recent.project(net.relay,strict,raw,sig)
            gap=float((choice-strict).abs().max())
            cuts=int((precise.argmax(1)!=scores.argmax(1)).sum())
        hits=scores.argmax(1)==target
        starts=inputs[2]
        assert torch.isfinite(losses).all() and torch.isfinite(scores).all()
        return losses,(hits,starts,raw.argmax(1)==target,choice.argmax(1)==route),gap,cuts


def norms(group):
    train=[v.grad.detach().float().norm()for v in group.parameters()if v.grad is not None]
    return float(torch.stack(train).norm())if train else 0.


def step(net,part,opt,row,j,device="cuda"):
    for g,lr in zip(opt.param_groups,RATES):
        g["lr"]=lr*min(1.,j/24.)*(.55+.45*math.cos(math.pi*(j-1)/STEPS))
    opt.zero_grad(set_to_none=True)
    half=device=="cuda"
    reference=tuple(x.to(device)for x in row[1])
    task=[tuple(x.to(device)for x in z)for z in row[2]]
    peer,labels=(x.to(device)for x in row[3:])
    tuition=part[-1]
    prior,_=propagate(net,reference,half)
    active=j in POINTS
    anchor,markers,delta,cuts=term(net,prior,active)
    first=anchor.mean()
    (MIX[0]*first).backward()
    cost0=float(first.detach())
    del prior,anchor,first
    outputs,sections,aux=course(net,tuition,task,peer,half)
    info=[markers]
    values=[]
    for z in outputs:
        loss,rec,gap,extra=term(net,z,active)
        info.append(rec)
        values.append(loss)
        delta=max(delta,gap)
        cuts+=extra
    vals=torch.cat(values)
    stage=torch.cat(sections)
    pools=(stage==0,(stage>=1)&(stage<=4),(stage>=5)&(stage<=6),stage>=7)
    terms=[vals[m].mean()for m in pools]
    cost=sum(w*v for w,v in zip(MIX[1:],terms,strict=True))
    if tuition.arm=="aux":
        teacher=F.binary_cross_entropy_with_logits(aux["direction"],labels.float())
        cost=cost+.1*teacher
    assert torch.isfinite(cost)
    cost.backward()
    gradients=[norms(g)for g in part]
    first_layer=norms(net.writer.base.layers[0])
    if j==1:
        assert gradients[0]>0 and gradients[1]>0 and first_layer>0
        assert all(p.grad is None for p in net.parameters()if not p.requires_grad)
        assert all(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.norm()>0 for p in part.parameters())
    norm=torch.nn.utils.clip_grad_norm_(part.parameters(),1.,error_if_nonfinite=True,foreach=False)
    with torch.no_grad():
        hit,starts,raw,route=[torch.cat(v)for v in zip(*info,strict=True)]
        assert int(starts.sum()-markers[1].sum())==36
        record=dict(j=j,sample=row[0],ticks=sum(r[0].numel() for r in [reference,*task]),
             live=sum(int(r[0].ne(0).sum()) for r in [reference,*task])+8,
             pieces=len(hit),correct=int(hit.sum()),starts=int(starts.sum()),began=int(hit[starts].sum()),
             raw=int(raw.sum()),sources=int(route.sum()),grad=float(norm),norms=gradients,first=first_layer,
             terms=[cost0,*[float(v)for v in terms]],cost=MIX[0]*cost0+float(cost),
             aux=float(teacher)if tuition.arm=="aux"else 0.,delta=delta,disagreed=cuts)
        for n,m in zip(("silent","detail","answer","extra"),pools,strict=True):
            v=hit[len(markers[0]):][m]
            record[n]=len(v)
            record["hit_"+n]=int(v.sum())
        record["prior"]=len(markers[0])
        record["hit_prior"]=int(markers[0].sum())
        record["size"]=float(aux["change"].norm()) if "change" in aux else 0.
        assert sum(record[k]for k in ("silent","detail","answer","extra","prior"))==record["pieces"]
    opt.step()
    if j in (1,STEPS)or 100<=j<=110:
        record.update(gradients=fingerprint({n:p.grad for n,p in part.named_parameters()if p.grad is not None}),
                      model=fingerprint(part.state_dict()),optim=fingerprint(opt.state_dict()),basis=tuition.check())
        assert all(int(s["step"])==j for s in opt.state.values())
    return record
