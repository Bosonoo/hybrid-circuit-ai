"""HEMSTITCH. Matched access to a learned no-write current inside the existing mixer."""
from pathlib import Path
import sys
import math
import time
import shutil
import hashlib
sys.path.insert(0,str(Path(__file__).resolve().parent))
import hemstitch_cases as c
import damask_fit as parent
from damask_fit import torch,F,m,base,save,read,wire,sha,digest
from torch import nn

DATA=(
 ("48dfe30bfc89008a872a4c9e694231d80e2011e23a3c71230cc340950578f320","5eba189e180fc56f3c687dc0b256343565a5d6e43dd394dc9d025938785755a4"),
 ("d1a4e008b0e77207e08a87463fd4dda97410a79badb564f3a9ecd987680d8218","6ebc2a8da7280e95a1193069561261b40e20a5070eeaf7186a96913d62f71f46"),
 ("d25f461d511680164a23ba73a91e50c46dbf73c94192b432569772a8d494f34e","633269b9c275ac393a1452e22cca9d5b70e25f8a4164a8980b43f6431282e222")
)
LR=.003


def code():
    return {**parent.code(),"hemstitch":sha(Path(__file__)),"hemstitch_cases":sha(Path(c.__file__)),
            "farclause_counts":sha(Path(c.far.__file__))}


class Scope(nn.Module):
    def __init__(self,arm):
        super().__init__()
        assert arm in c.ARMS
        self.arm=arm
        if arm=="gru":
            self.encode=nn.GRU(m.HIDDEN,6,batch_first=True,bidirectional=True)
            self.final=nn.Linear(12,1)
        else:
            self.encode=nn.Linear(3*m.HIDDEN,16)
            self.final=nn.Linear(16,1)
        nn.init.zeros_(self.final.weight)
        nn.init.zeros_(self.final.bias)

    def forward(self,v,valid):
        t=v.size(1)
        if self.arm=="gru":
            packed=nn.utils.rnn.pack_padded_sequence(v,valid.sum(1),batch_first=True,enforce_sorted=False)
            z=nn.utils.rnn.pad_packed_sequence(self.encode(packed)[0],batch_first=True,total_length=t)[0]
        else:
            pos=torch.arange(t,device=v.device)
            bound=2 if self.arm=="local"else m.BOUND
            mask=((pos[:,None]-pos[None,:]).abs()<=bound)[None]&valid[:,None,:]
            # No valid row can be empty. Blank padded rows are ignored.
            avg=mask.to(v.dtype)@v/mask.sum(2,keepdim=True).clamp_min(1)
            top=v[:,None].masked_fill(~mask[:,:,:,None],-1.e4).amax(2)
            z=self.encode(torch.cat((v,avg,top),2)).tanh()
        return self.final(z)


class Mixer(parent.Links):
    def __init__(self,book,arm):
        super().__init__(book,"residual")
        self.context.requires_grad_(False)
        self.scope=Scope(arm)

    def trace(self,seen):
        # Same contact calculation as LOOM, with only the final no-write
        # logit changed. Return extra score tensors for the supervised fit.
        x,values,valid=seen
        b,t,_=x.shape
        windows=F.pad(x,(0,0,2,2)).unfold(1,5,1).flatten(2)
        local=self.window(windows).tanh()
        v=local+self.mix(local).tanh()
        controls=self.saline(v)
        focus=controls[:,:,0].masked_fill(~valid,-1.e4)
        weight=focus.softmax(1)
        look=(weight.unsqueeze(1)@v).squeeze(1)
        drive=torch.cat((look,(v*valid[:,:,None]).sum(1)/valid.sum(1,True).float(),
                         v.masked_fill(~valid[:,:,None],-1.e4).amax(1)),1)
        choose=self.route(self.question(drive).tanh())
        addr=values[:,:,:m.ADDR]/math.sqrt(m.ADDR)
        query=F.normalize((weight.unsqueeze(1)@addr).squeeze(1),dim=1,eps=1.e-5)
        d=self.distance[:t,:t].expand(b,t,t)
        edge=self.offer(v).gather(2,d)+self.accept(v).gather(2,d).transpose(1,2)
        edge=edge+self.source(v)@self.target(v).transpose(1,2)/math.sqrt(12)
        mask=self.allow[:t,:t]&valid[:,None,:]&valid[:,:,None]
        extra=self.scope(v,valid)
        logits=torch.cat((edge.masked_fill(~mask,-1.e4),controls[:,:,1:2]+extra),2)
        prob=logits.softmax(2)[:,:,:t]
        return (addr,prob,query,choose),logits,focus,extra

    def activity(self,seen):
        return self.trace(seen)[0]


def folder(out,i,a):
    assert out==out.resolve()and out.is_dir() and not any((p/".git").exists() for p in (out,*out.parents))
    assert i in (1,2,3)and a in c.ARMS
    root=out/"v2hemstitch27"
    d=root/(a+str(i))
    assert root==root.resolve()and d==d.resolve()
    return d


def guard(out,start):
    assert time.monotonic()-start<3600 and shutil.disk_usage(out).free>17*2**30
    root=out/"v2hemstitch27"
    assert root==root.resolve()
    assert sum(p.stat().st_size for p in root.rglob("*")if p.is_file())<24*2**20


def create(s,i,arm):
    seed=320817+167*i
    torch.manual_seed(seed)
    old=parent.Links(s.book,"residual")
    torch.manual_seed(seed)
    net=Mixer(s.book,arm)
    initial={k:x for k,x in net.state_dict().items() if not k.startswith("scope.")}
    assert digest(initial)==digest(dict(old.state_dict()))
    n=sum(p.numel()for p in net.scope.parameters())
    assert n==(1453 if arm=="gru"else 1569)
    batch=c.lesson(i,1)
    inputs=s.lines([r[0] for r in batch])
    with torch.no_grad():
        memory=torch.linspace(-1.,1.,m.ADDR*m.VALUE).view(1,m.ADDR,m.VALUE).expand(len(batch),-1,-1)
        a=old(memory,inputs)
        b=net(memory,inputs)
        assert all(torch.equal(x,y)for x,y in zip(a,b))
        assert not net.trace(inputs)[3].any()
    cfg=dict(arm=arm,seed=i,rng=seed,steps=c.STEPS,code=code(),engine=str(torch.__version__),lr=LR,
            base=wire.PARENTS[i-1],extra=n,first=digest(net.state_dict()),prior=digest(initial),
            learned=sum(p.numel()for p in net.parameters()if p.requires_grad),
            count=sum(p.numel()for p in net.parameters()),deck=DATA[i-1][0],lessons=DATA[i-1][1])
    return net,torch.optim.Adam([p for p in net.parameters()if p.requires_grad],lr=LR,foreach=False),cfg


def step(net,opt,s,i,j):
    batch=c.lesson(i,j)
    x=s.lines([v[0]for v in batch])
    valid=x[2]
    n,t=valid.shape
    target=torch.full((n,t),t,dtype=torch.long)
    ask,hit,route,depth=[],[],[],[]
    for k,(_,edges,idx,level,action) in enumerate(batch):
        for src,dst in edges:target[k,src]=dst
        route.append(action)
        if idx is not None:
            ask.append(k)
            hit.append(idx)
            depth.append(level)
    opt.zero_grad(set_to_none=True)
    (_,_,_,mode),logits,focus,extra=net.trace(x)
    w=torch.where(target==t,1.,10.)*valid
    costs=F.cross_entropy(logits.transpose(1,2),target,reduction="none")
    write=((costs*w).sum(1)/w.sum(1)).mean()
    ask=torch.tensor(ask)
    focus_loss=F.cross_entropy(focus[ask],torch.tensor(hit))
    depth_loss=F.binary_cross_entropy_with_logits(mode[ask,3],torch.tensor(depth).float())
    route_loss=F.cross_entropy(mode[:,:3],torch.tensor(route))
    loss=write+focus_loss+depth_loss+route_loss
    assert torch.isfinite(loss)
    loss.backward()
    grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,foreach=False,error_if_nonfinite=True)
    if j<=2:
        assert net.scope.final.weight.grad.abs().max()>0
        g=max(p.grad.abs().max().item()for p in net.scope.encode.parameters())
        assert (g>0)==(j>1)
    opt.step()
    return (j,c.pin(batch),float(loss.detach()),float(grad),
            int(((logits.argmax(2)==target)|(~valid)).all(1).sum()),
            int((mode[:,:3].argmax(1)==torch.tensor(route)).sum()))


def capture(net,opt,cfg,j,tape):
    return dict(params=net.state_dict(),opt=opt.state_dict(),rng=torch.get_rng_state(),
                cfg=cfg,step=j,train=tape)


def checkpoint(d,net,opt,cfg,j,history):
    f=d/f"step{j}.pt"
    state=capture(net,opt,cfg,j,history)
    proof=dict(digest=digest(state),step=j,model=digest(state["params"]))
    if f.exists():
        assert digest(torch.load(f,map_location="cpu",weights_only=True))==proof["digest"]
    else:
        save(f,state)
    note=f.with_suffix(".json")
    proof.update(file=sha(f))
    if note.exists():assert read(note)==proof
    else:save(note,proof)
    return proof


def restore(d,net,opt,cfg,j):
    f=d/f"step{j}.pt"
    proof=read(f.with_suffix(".json"))
    assert sha(f)==proof["file"]
    state=torch.load(f,map_location="cpu",weights_only=True)
    assert digest(state)==proof["digest"]and state["cfg"]==cfg and state["step"]==j
    net.load_state_dict(state["params"],strict=True)
    opt.load_state_dict(state["opt"])
    torch.set_rng_state(state["rng"])
    assert digest(net.state_dict())==proof["model"]
    assert len(state["train"])==j
    return state["train"]


def fit(s,parent_model,out,i,arm,phase):
    start=time.monotonic()
    guard(out,start)
    d=folder(out,i,arm)
    d.mkdir(exist_ok=True,parents=True)
    net,opt,cfg=create(s,i,arm)
    target=d/(phase+".json")
    if target.exists():
        assert read(target)["cfg"]==cfg
        print("already complete",i,arm,phase,flush=True)
        return
    pilot=phase=="pre"
    if pilot:tape=[]
    else:
        pre=read(d/"pre.json")
        assert pre["cfg"]==cfg and pre["upper"]<3600
        tape=restore(d,net,opt,cfg,100)
    for j in range(len(tape)+1,(110 if pilot else c.STEPS)+1):
        row=step(net,opt,s,i,j)
        tape.append(row)
        if j in (100,c.STEPS):
            guard(out,start)
            check=checkpoint(d,net,opt,cfg,j,tape)
        if j==110 and not pilot:assert digest(tape)==pre["pilot"]
        if j in (100,110,512,1024):
            print(i,arm,j,round(row[2],4),row[-2:],round(time.monotonic()-start,1),flush=True)
        if j%256==0:guard(out,start)
    cfg_hash=hashlib.sha256()
    for v in tape:cfg_hash.update(v[1].encode("ascii"))
    if not pilot:assert cfg_hash.hexdigest()==cfg["lessons"]
    assert wire.flat(parent_model)==cfg["base"]and all(p.grad is None for p in parent_model.parameters())
    elapsed=time.monotonic()-start
    upper=elapsed*1.25*c.STEPS/110+120 if pilot else pre["upper"]
    guard(out,start)
    save(target,dict(cfg=cfg,seconds=elapsed,upper=upper,record=check,
                     pilot=digest(tape[:110]),full=digest(tape),from_step=0 if pilot else 100))
    print("HEMSTITCH",i,arm,phase,"upper",round(upper,1),flush=True)
    assert upper<3600


def obtain(s,out,i,arm):
    d=folder(out,i,arm)
    net,opt,cfg=create(s,i,arm)
    p=read(d/"pre.json")
    full=read(d/"fit.json")
    assert cfg==p["cfg"]==full["cfg"] and full["upper"]==p["upper"]<3600
    tape=restore(d,net,opt,cfg,c.STEPS)
    assert digest(tape[:110])==full["pilot"]==p["pilot"]
    assert digest(tape)==full["full"]
    return net.eval().requires_grad_(False),full


def run():
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    home,out=map(Path,sys.argv[1:3])
    phase=sys.argv[3]
    assert phase in ("check","pre","fit")
    for q in sys.argv[4:]:
        i=int(q)
        guards=time.monotonic()
        parent_model,s=base.setup(home,i)
        assert c.pin({panel:c.cases(i,panel) for panel in c.VIEWS})==DATA[i-1][0]
        for a in c.ARMS:
            if phase=="check":
                net,opt,cfg=create(s,i,a)
                for j in [1,2]:step(net,opt,s,i,j)
                print(i,a,cfg["learned"],cfg["count"],"identity and gradient OK",flush=True)
            else:fit(s,parent_model,out,i,a,phase)
        del parent_model,s
        guard(out,guards)


if __name__=="__main__":
    run()
