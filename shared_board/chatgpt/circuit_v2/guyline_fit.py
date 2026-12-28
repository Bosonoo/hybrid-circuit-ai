"""GUYLINE. Four matched adaptations of the same circuit contacts on each start."""
from pathlib import Path
from copy import deepcopy
import sys,shutil,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import widespanr_cases as lessons
from widespanr_cases import (STEPS,packets,plan,pin)
from widespanr_fit import PINS,held,compare
from switchplate_cell import F,FEATURE
from loom_cell import BODY
ARMS=("plain","hide","anchor","both")
WEIGHTS=dict.fromkeys(ARMS,8232)
DEPTH=dict.fromkeys(ARMS,True)
import wordfront_run as old
from wordfront_run import parts,fit,fingerprint,read,save,sha,torch
from switchplate_fit import checkpoint,snapshot
ROOT="v2guyline28"
ALL=("initial",*ARMS)
def code():
    return dict(base=pin(old.code()),prior=sha(Path(lessons.__file__).with_name("widespanr_fit.py")),course=sha(Path(lessons.__file__)),fit=sha(Path(__file__)))


def place(h,i,arm=None):
    assert h.is_dir()and h==h.resolve()and i in (1,2,3)and arm in (None,*ARMS)
    d=h/ROOT/str(i)/(arm or "")
    assert d.resolve()==d and not any((q/".git").exists()for q in (d,*d.parents))
    return d


def guard(h,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(h).free>17*2**30
    assert sum(p.stat().st_size for p in (h/ROOT).rglob("*")if p.is_file())<2**30


def contact(original,a):
    net=deepcopy(original).requires_grad_(False)
    assert a in ARMS and fingerprint(net.state_dict())==fingerprint(original.state_dict())
    net.gap.requires_grad_(True)
    net.posts.requires_grad_(True)
    if DEPTH[a]:net.local.requires_grad_(True);net.mix.requires_grad_(True)
    assert sum(w.numel()for w in net.parameters()if w.requires_grad)==WEIGHTS[a]
    return net


def drop(shape,i,j):
    n,t,width=shape
    assert width==FEATURE*5
    rng=torch.Generator().manual_seed(28091104+104729*i+j)
    seen=torch.rand((n,t,1,5),generator=rng)>=.25
    seen[:,:,:,2]=True
    intact=torch.ones((n,t,FEATURE-BODY,5),dtype=torch.bool)
    gate=torch.cat((seen.expand(-1,-1,BODY,-1),intact),2)
    return gate.flatten(2)


def teach(model,core,opt,data,a,i,j):
    assert a in ARMS
    use=a in ("hide","both")
    fixed=a in ("anchor","both")
    seen,tag,site,focus,edge=data
    t=edge.size(1)
    opt.zero_grad(set_to_none=True)
    with torch.no_grad():
        expected=core(seen)[0]
        valid=expected.argmax(1)==tag
    clean=model(seen)[0]
    prior=F.kl_div((clean/2.).log_softmax(-1),(expected/2.).softmax(-1),reduction="none").sum(1)
    protect=4.*prior[valid].sum()/valid.sum().clamp_min(1)
    keep=drop((len(tag),t,FEATURE*5),i,j)
    def mask(_,args):
        assert args[0].shape==keep.shape
        return (args[0]*keep,)if use else args
    handle=model.local.register_forward_pre_hook(mask)
    try:route,start,links,support,_=model(seen)
    finally:handle.remove()
    ask=site>=0
    case=F.cross_entropy(route,tag,reduction="none")
    usual=tag==0
    express=(case[usual].mean()+case[~usual].mean())*.5
    goal=-support[ask,site[ask]].clamp_min(1.e-12).log()
    target=goal.mean()if len(goal)else goal.sum()
    local=F.cross_entropy(start[ask],focus[ask],reduction="sum")/ask.sum().clamp_min(1)
    where=seen[2]
    deposits=edge< t
    true=deposits&where
    ignored=~deposits&where
    log=F.cross_entropy(links.transpose(1,2),edge,reduction="none")
    write=.5*(log[true].mean()+log[ignored].mean())
    loss=express+target+.5*(local+write)
    if fixed:loss=loss+2.*protect
    assert loss.isfinite()
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True,foreach=False)
    opt.step()
    return dict(kl=float(protect.detach()),eligible=int(valid.sum()),dropped=int((~keep).sum()),
             loss=float(loss.detach()),norm=float(norm),n=len(tag),open=int(route.argmax(1).eq(tag).sum()),
             valid=int(where.sum()),pad=where.numel(),live=int(ask.sum()),posted=int(true.sum()),
             query=int((start.argmax(1)==focus).sum()),linked=int((links.argmax(2)==edge)[true].sum()),
             choice=int((support.argmax(1)==site).sum()),seen=float(target.detach()))


def train(h,i,stack,base,deck,a,phase,t0):
    assert a in ARMS and phase in ("pre","fit")
    begin=time.monotonic()
    guard(h,t0)
    pre=phase=="pre"
    d=place(h,i,a)
    d.mkdir(parents=True,exist_ok=True)
    dest=d/(phase+".json")
    core,s=stack[-1],stack[2]
    net=contact(core,a)
    assert not any(p.requires_grad for p in core.parameters())
    examples,limit=2,(110 if pre else STEPS)
    sample=PINS[i-1][examples-1]
    fixed=held(net)
    cfg=dict(seed=i,arm=a,deck=deck,course=sample,base=base,code=code(),original=fingerprint(core.state_dict()),
          frozen=fixed,steps=STEPS,adjust=WEIGHTS[a],lr=.001,engine=str(torch.__version__))
    if dest.exists():
        prior=read(dest)
        assert cfg==prior["cfg"]
        checkpoint(d,100 if pre else STEPS,cfg,prior["mark"])
        return
    opt=torch.optim.Adam([p for p in net.parameters()if p.requires_grad],lr=.001,foreach=False)
    entries=[]
    if not pre:
        first=read(d/"pre.json")
        assert first["cfg"]==cfg
        ck=checkpoint(d,100,cfg,first["mark"])
        entries=first["entries"][:100]
        assert pin(entries)==ck["log"]
        net.load_state_dict(ck["net"],strict=True)
        opt.load_state_dict(ck["opt"])
    for j in range(len(entries)+1,limit+1):
        batch=packets(i,j)[examples]
        data=fit.make(s,batch)
        if j==1:
            with torch.no_grad():assert compare(net(data[0]),core(data[0]))
        entry=teach(net,core,opt,data,a,i,j)
        entry.update(j=j,examples=pin(batch))
        if j in (1,100,STEPS)or 101<=j<=110 or not j%80:
            assert held(net)==fixed
            assert all(p.grad is not None and p.grad.isfinite().all()for p in net.parameters()if p.requires_grad)
            assert all(p.isfinite().all()for p in net.parameters())
            entry.update(optim=fingerprint(opt.state_dict()),model=fingerprint(net.state_dict()),
              grads=fingerprint({k:p.grad for k,p in net.named_parameters()if p.requires_grad}),
              gap=float(net.gap.grad.norm()),posts=float(net.posts.weight.grad.norm()),
              local=float(net.local.weight.grad.norm())if DEPTH[a]else 0.)
            guard(h,t0)
        if not pre and j<=110:assert entry==first["entries"][j-1]
        entries.append(entry)
        if j in (100,STEPS):
            mark=snapshot(d,j,dict(step=j,cfg=cfg,net=net.state_dict(),opt=opt.state_dict(),log=pin(entries)))
    assert held(net)==fixed and cfg["original"]==fingerprint(core.state_dict())
    assert entries[0]["model"]!=cfg["original"]
    for k in ("gap","posts")+(("local",)if DEPTH[a]else ()):
        assert max(r.get(k,0.)for r in entries)>0.
    if not pre:
        assert pin([z["examples"]for z in entries])==sample
        assert sum(z["posted"]for z in entries)==5120 and sum(z["live"]for z in entries)==2240
        if a=="plain":
            from widespanr_fit import load as prior
            _,reference=prior(h,i,"sharedwide",core)
            for x,y in zip(entries,reference["entries"],strict=True):
                assert all(x[k]==v for k,v in y.items()),x["j"]
    guard(h,t0)
    save(dest,dict(cfg=cfg,mark=mark,entries=entries,replay=0 if pre else 10,seconds=time.monotonic()-begin))
    print("GUYLINE",i,phase,a,len(entries),sum(v["choice"]for v in entries[-80:]),
          sum(v["linked"]for v in entries[-80:]),round(time.monotonic()-begin,1),flush=True)


def load(h,i,a,original):
    d=place(h,i,a)
    pre,end=[read(d/(g+".json"))for g in ("pre","fit")]
    cfg=end["cfg"]
    assert cfg==pre["cfg"]and cfg["arm"]==a and cfg["seed"]==i and cfg["code"]==code()
    assert cfg["original"]==fingerprint(original.state_dict())
    assert end["replay"]==10 and cfg["adjust"]==WEIGHTS[a] and cfg["steps"]==STEPS
    assert len(pre["entries"])==110 and end["entries"][:110]==pre["entries"]
    assert len(end["entries"])==STEPS
    assert pin([z["examples"]for z in end["entries"]])==cfg["course"]==PINS[i-1][1]
    for obj,n in ((pre,100),(end,STEPS)):
        u=checkpoint(d,n,cfg,obj["mark"])
        assert pin(obj["entries"][:n])==u["log"]and fingerprint(u["net"])==obj["entries"][n-1]["model"]
    net=contact(original,a)
    assert held(net)==cfg["frozen"]
    net.load_state_dict(u["net"],strict=True)
    assert held(net)==cfg["frozen"]
    return net.eval().requires_grad_(False),end


if __name__=="__main__":
    fit.setup()
    h,out=map(Path,sys.argv[1:3])
    for label in sys.argv[4:]:
        t0=time.monotonic()
        i=int(label)
        deck=plan(i)
        assert (deck["close"],deck["span"])==PINS[i-1]
        stack,base=parts(h,out,i)
        for a in ARMS:train(h,i,stack,base,deck,a,sys.argv[3],t0)
