"""HEMSTITCHR. One amended lesson on the same numerical circuit and batches."""
from pathlib import Path
import sys,hashlib,shutil,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import hemstitchr_cases as data
import hemstitch as h
from hemstitch import c,torch,F,base,read,save,sha,digest,wire
PINS=(
    ("a6b2b3bd13ae3680a08c5f313138939ee015e2e8c84fdb31e00bb1858d7cec86",
     "d0b5c4949c6e88ca10168d78d0030634c53e377c96c67dbc85455f286740f3a7",
     "520f818a9a387562ebf14019357dbe247dc80742bda2b349567fbf3c97a49ec3"),
    ("ff0d56e03050c14fbc72cc750d28709ce1660c28435357a03aaf0067b7243b75",
     "e7e848e303905445ec8579698cad3f2d4619edb6782a32ec1ba4dfe526dce16f",
     "cd4ce6d1dd69461332d7cbfc0f4daacd4adb855310e65ab448b690f95b4f0a9d"),
    ("5f05bd034cce822d5c661b8084c91ffe78f7a96a019141ad1dec65e3efe2c7de",
     "4c5bedd3bf2c73b3ab839c3e79808850511f655e37232a4486c6af2e173ca1a3",
     "2626d41d1bf4e6d332e1b120dc4ac221dadff6e72f7a5de11239eb5852206dc2"),
)


def code():
    return dict(**h.code(),hemstitchr=sha(Path(__file__)),hemstitchr_cases=sha(Path(data.__file__)))


def guard(out,start):
    assert time.monotonic()-start<3600 and shutil.disk_usage(out).free>17*2**30
    root=out/"v2hemstitchr27"
    assert root==root.resolve() and out.resolve()==out
    assert not any((p/".git").exists()for p in (out,*out.parents))
    assert sum(p.stat().st_size for p in root.rglob("*")if p.is_file())<64*2**20


def folder(out,i,a,kind):
    assert i in (1,2,3)and a in c.ARMS and kind in data.KINDS
    d=out/"v2hemstitchr27"/(kind+"_"+a+str(i))
    assert d.resolve()==d
    return d


def init(s,out,i,a,kind):
    net,opt,original=h.create(s,i,a)
    assert c.pin(data.deck(i))==PINS[i-1][0]
    previous=h.folder(out,i,a)
    ref=read(previous/"pre.json")
    assert ref["cfg"]==original and ref["record"]["file"]==sha(previous/"step100.pt")
    state=torch.load(previous/"step100.pt",map_location="cpu",weights_only=True)
    assert digest(state)==ref["record"]["digest"] and state["cfg"]==original
    first=state["train"][0]
    tag=PINS[i-1][1+data.KINDS.index(kind)]
    cfg=dict(original=original,code=code(),kind=kind,deck=PINS[i-1][0],extra=tag,
             earlier=ref["record"]["file"],first_loss=first[2])
    return net,opt,cfg,first


def step(net,opt,s,i,j,kind,reference):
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
    if j==1:
        assert reference[:3]==(j,c.pin(batch),float(loss.detach()))
    labels=data.targets(batch,i,j,kind)
    pick,src,dst,sign=torch.tensor(labels,dtype=torch.long).unbind(1)
    edge=logits[pick,src]
    win=edge.gather(1,dst[:,None]).squeeze(1)
    others=edge.scatter(1,dst[:,None],float("-inf"))
    margin=win-others.logsumexp(1)
    balanced=F.softplus(2.-sign*margin).mean()
    total=loss+balanced
    assert torch.isfinite(total)
    total.backward()
    grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,foreach=False,error_if_nonfinite=True)
    if j<=2:
        assert net.scope.final.weight.grad.abs().max()>0
        g=max(p.grad.abs().max().item()for p in net.scope.encode.parameters())
        assert (g>0)==(j>1)
    opt.step()
    return (j,c.pin(batch),float(loss.detach()),float(grad),
            int(((logits.argmax(2)==target)|(~valid)).all(1).sum()),
            int((mode[:,:3].argmax(1)==torch.tensor(route)).sum()),
            c.pin(labels),float(balanced.detach()),int((sign*margin>0).sum()))


def fit(s,out,i,a,kind,phase):
    start=time.monotonic()
    guard(out,start)
    net,opt,cfg,reference=init(s,out,i,a,kind)
    if phase=="check":
        for j in (1,2):step(net,opt,s,i,j,kind,reference)
        print("HEMSTITCHR",i,a,kind,"first loss identical and gradients checked",flush=True)
        return
    d=folder(out,i,a,kind)
    d.mkdir(parents=True,exist_ok=True)
    dest=d/f"{phase}.json"
    if dest.exists():
        assert read(dest)["cfg"]==cfg
        return
    early=phase=="pre"
    if early:
        tape=[]
    else:
        prev=read(d/"pre.json")
        assert prev["cfg"]==cfg and prev["upper"]<3600
        tape=h.restore(d,net,opt,cfg,100)
    for j in range(len(tape)+1,(110 if early else c.STEPS)+1):
        tape.append(step(net,opt,s,i,j,kind,reference))
        if j in (100,c.STEPS):
            guard(out,start)
            checkpoint=h.checkpoint(d,net,opt,cfg,j,tape)
        if j==110 and not early:assert digest(tape)==prev["pilot"]
        if j%256==0:guard(out,start)
    duration=time.monotonic()-start
    upper=120+duration*1.25*c.STEPS/110 if early else prev["upper"]
    if not early:
        for col,key in ((1,cfg["original"]["lessons"]),(6,cfg["extra"])):
            assert hashlib.sha256("".join(v[col]for v in tape).encode("ascii")).hexdigest()==key
    guard(out,start)
    save(dest,dict(cfg=cfg,pilot=digest(tape[:110]),entire=digest(tape),model=checkpoint,
                   seconds=duration,upper=upper,from_step=0 if early else 100))
    print("HEMSTITCHR",i,a,kind,phase,len(tape),round(duration,2),round(upper,1),flush=True)
    assert upper<3600


def obtain(s,out,i,a,kind):
    d=folder(out,i,a,kind)
    net,opt,cfg,first=init(s,out,i,a,kind)
    p,f=read(d/"pre.json"),read(d/"fit.json")
    assert p["cfg"]==f["cfg"]==cfg and f["upper"]==p["upper"]<3600 and f["from_step"]==100
    assert p["model"]["file"]==sha(d/"step100.pt")and f["model"]["file"]==sha(d/"step1024.pt")
    tape=h.restore(d,net,opt,cfg,c.STEPS)
    assert digest(tape)==f["entire"]and digest(tape[:110])==p["pilot"]==f["pilot"]
    return net.eval().requires_grad_(False),f


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    home,out=map(Path,sys.argv[1:3])
    phase=sys.argv[3]
    assert phase in ("check","pre","fit")
    for k in sys.argv[4:]:
        i=int(k)
        core,s=base.setup(home,i)
        for kind in data.KINDS:
            for a in c.ARMS:fit(s,out,i,a,kind,phase)
        assert wire.flat(core)==wire.PARENTS[i-1] and all(v.grad is None for v in core.parameters())
        del core,s
