"""FLYTALE. Fit contact reader only. Re-open at step 100 in a separate invocation."""
import sys,json,time
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flytale_cell as c
from flytale_cell import d
import flyloop_run as lib
from flyloop_exam import seal

N=768


def site(h,i,arm):
    assert i in (1,2,3)and arm in c.READERS
    return h/f"v2flytale{i}"/arm


def code():
    return {n:seal(Path(__file__).with_name(n+".py").read_bytes())for n in (
        "flytale_cell","flytale_cases","flytale_run","flyvault_cases","flyloop_run","flyloop_exam")}


def init(i,a):
    m=c.Reader(i,a)
    return m,torch.optim.Adam(m.parameters(),lr=.007,foreach=False)


def step(m,opt,i,j):
    x,teacher=d.batch(i,j)
    opt.zero_grad(set_to_none=True)
    z,_=m.flow(x)
    err=c.objective(z,teacher)
    err.backward()
    norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True,foreach=False)
    opt.step()
    return dict(step=j,loss=float(err.detach()),grad=float(norm),stream=seal(x,teacher),net=lib.digest(m),
                drive=seal(z),choice=seal(c.contacts(z)))


def check(i):
    assert d.verify()
    for a in c.READERS:
        reader,opt=init(i,a)
        x,y=d.batch(i,42)
        w=x.clone()
        w[17:]=0
        z,h=reader.flow(x)
        y.zero_()
        a1,a2=reader.flow(w)
        assert torch.equal(z[:17],a1[:17])and torch.equal(h[:17],a2[:17])
        p,s=reader.flow(x[17:],h[16])
        assert torch.equal(c.contacts(p),c.contacts(z[17:]))
        assert (s-h[17:]).abs().max()<1e-6 and (p-z[17:]).abs().max()<1e-6
        u=step(reader,opt,i,1)
        assert all(v.grad is not None and v.grad.norm()>0 for v in reader.parameters())
        print(a,reader.n,6*reader.width,u["loss"],flush=True)


def run(h,i,a,again):
    t=time.monotonic()
    root=site(h,i,a)
    root.mkdir(parents=True,exist_ok=True)
    m,opt=init(i,a)
    initial=lib.digest(m)
    cut,final=root/"cut.pt",root/"final.pt"
    book=root/"fit.json"
    if not again:
        assert not book.exists()and not (root/"repeat.json").exists()
        trace=[]
        for j in range(1,N+1):
            trace.append(step(m,opt,i,j))
            if j==100:
                if not cut.exists():
                    with cut.open("xb")as fp:torch.save(lib.state(m,opt),fp)
                assert all(torch.equal(t,torch.load(cut,weights_only=True)["net"][k])
                           for k,t in m.state_dict().items())
            if j in (1,100,110,256,512,768):
                print(i,a,j,round(trace[-1]["loss"],6),round(time.monotonic()-t,1),flush=True)
        if not final.exists():
            with final.open("xb")as fp:torch.save(m.state_dict(),fp)
        first=lib.digest(m)
        m.load_state_dict(torch.load(final,weights_only=True))
        assert lib.digest(m)==first
        proof=dict(seed=i,reader=a,n=m.n,width=m.width*6,steps=N,code=code(),
            start=initial,last=first,cut=seal(cut.read_bytes()),weights=seal(final.read_bytes()),
            rows=seal(json.dumps(trace,sort_keys=True).encode()))
        lib.save(book,dict(proof=proof,trace=trace,seconds=time.monotonic()-t))
    else:
        info=json.loads(book.read_bytes())
        p=info["proof"]
        assert p["seed"]==i and p["reader"]==a and p["code"]==code() and p["start"]==initial
        assert seal(cut.read_bytes())==p["cut"] and seal(final.read_bytes())==p["weights"]
        assert seal(json.dumps(info["trace"],sort_keys=True).encode())==p["rows"]
        lib.install(m,opt,torch.load(cut,weights_only=True))
        assert lib.digest(m)==info["trace"][99]["net"]
        assert [step(m,opt,i,j)for j in range(101,111)]==info["trace"][100:110]
        m.load_state_dict(torch.load(final,weights_only=True))
        assert p["last"]==lib.digest(m)==info["trace"][-1]["net"]
        lib.save(root/"repeat.json",dict(proof=p,checked=10,seconds=time.monotonic()-t))
        print("repeat",a,i,flush=True)


def load(h,i,a):
    r=site(h,i,a)
    p,q=[json.loads((r/(name+".json")).read_bytes())["proof"]for name in ("fit","repeat")]
    assert p==q and q["code"]==code()and q["seed"]==i and q["reader"]==a
    assert seal((r/"final.pt").read_bytes())==q["weights"]
    m,_=init(i,a)
    m.load_state_dict(torch.load(r/"final.pt",weights_only=True))
    assert lib.digest(m)==q["last"]
    return m.eval(),q


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    root,i,a=Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
    if a=="check":check(i)
    else:
        mode=sys.argv[4]
        assert mode in ("fit","repeat")
        run(root,i,a,mode=="repeat")
