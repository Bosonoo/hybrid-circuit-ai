"""WIDESPANR. Four matched adaptations of the same circuit contacts on each start."""
from pathlib import Path
from copy import deepcopy
import sys,shutil,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import widespanr_cases as lessons
from widespanr_cases import (ARMS,DEPTH,WEIGHTS,STEPS,packets,plan,pin)
import wordfront_run as old
from wordfront_run import parts,fit,fingerprint,read,save,sha,torch
from switchplate_fit import checkpoint,snapshot
ROOT="v2widespanr28"
ALL=("initial",*ARMS)
PINS=(
("d27cec7aac80a3685c02eddd50de78adb23eebc25dfc36a8c7838740e6e13b31","b87054ffabb2e90ef12d7a69fc20bcb04e3976473740961d4b7146b9764ea2ee"),
("f0e208b860cf59a8e383e32e4aed00969d064b31418a2ae87ce840bd2d1d698c","8f33e0c2de120a8ea4d9aa9a0742d89a58f0b882ac526cb872b0dde83bc44e6c"),
("aa4aa1e3d77db7e3cf6d3c8dc3c17f80b4c6e7370884a726c6e5ea435ed8ebce","e0431f767d4b53201af7befad7ab227d0907251172ccfe806d8eed8235d1a034"))


def code():
    return dict(base=pin(old.code()),course=sha(Path(lessons.__file__)),fit=sha(Path(__file__)))


def place(h,i,arm=None):
    assert h.is_dir()and h==h.resolve()and i in (1,2,3)and arm in (None,*ARMS)
    d=h/ROOT/str(i)/(arm or "")
    assert d.resolve()==d and not any((q/".git").exists()for q in (d,*d.parents))
    return d


def guard(h,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(h).free>17*2**30
    assert sum(p.stat().st_size for p in (h/ROOT).rglob("*")if p.is_file())<2**30


def held(net):
    return fingerprint({k:p for k,p in net.named_parameters()if not p.requires_grad})


def contact(original,a):
    net=deepcopy(original).requires_grad_(False)
    assert a in ARMS and fingerprint(net.state_dict())==fingerprint(original.state_dict())
    net.gap.requires_grad_(True)
    net.posts.requires_grad_(True)
    if DEPTH[a]:net.local.requires_grad_(True);net.mix.requires_grad_(True)
    assert sum(w.numel()for w in net.parameters()if w.requires_grad)==WEIGHTS[a]
    return net


def compare(x,y):
    return torch.equal(x,y)if torch.is_tensor(x)else all(compare(a,b)for a,b in zip(x,y,strict=True))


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
    examples,limit=(2 if a.endswith("wide")else 1),(110 if pre else STEPS)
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
        entry=fit.step(net,opt,data,True)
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
    guard(h,t0)
    save(dest,dict(cfg=cfg,mark=mark,entries=entries,replay=0 if pre else 10,seconds=time.monotonic()-begin))
    print("WIDESPANR",i,phase,a,len(entries),sum(v["choice"]for v in entries[-80:]),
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
    assert pin([z["examples"]for z in end["entries"]])==cfg["course"]==PINS[i-1][int(a.endswith("wide"))]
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
