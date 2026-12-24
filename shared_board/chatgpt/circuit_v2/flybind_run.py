"""FLYBIND. Matched input and contact training, local state only."""
from pathlib import Path
import sys,json,time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flybind_cell as cell
import flytaler_run as prior
from flytaler_run import c,seal,lib,N,d


def site(h,i,k,arm):
    assert i in (1,2,3)and k in c.READERS and arm in cell.ARMS
    if arm=="full":return prior.site(h,i,k,"joint")
    return h/f"v2flybind{i}"/arm/k


def code():
    return dict(parent=prior.code(),train=seal(Path(__file__).read_bytes()),
                cell=seal(Path(cell.__file__).read_bytes()))


def init(i,k,arm):
    m=cell.make(i,k,arm)
    return m,torch.optim.Adam(m.parameters(),lr=.007,foreach=False)


def wire(m):
    return seal(m.wire)if isinstance(m,cell.Split)else seal(b"dense")


def account(h,i,k):
    _,p=prior.load(h,i,k,"joint")
    book=json.loads((site(h,i,k,"full")/"fit.json").read_bytes())
    assert len(book["trace"])==N and book["proof"]==p
    assert seal(json.dumps(book["trace"],sort_keys=True).encode())==p["rows"]
    return book


def step(m,opt,i,j,ref):
    x,y,orig,(count,moved,total)=d.batch(i,j,"joint")
    record=dict(step=j,stream=seal(x,y),order=count,moved=moved,available=total,
                ticks=x.numel(),labels=seal(y),pauses=seal(x==0),parent=seal(orig,y))
    assert record.items()<=ref.items()
    opt.zero_grad(set_to_none=True)
    z,_=m.flow(x)
    loss=c.objective(z,y)
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True,foreach=False)
    opt.step()
    return dict(**record,loss=float(loss.detach()),grad=float(norm),net=lib.digest(m),
                drive=seal(z),choice=seal(c.contacts(z)))


def check(h,i):
    x,y,*_=d.batch(i,1,"joint")
    for k in c.READERS:
        source=account(h,i,k)["trace"][0]
        initial=set()
        wires=set()
        for a in cell.FIT:
            m,opt=init(i,k,a)
            if a in cell.DIVIDED:
                initial.add(lib.digest(m))
                wires.add(wire(m))
                assert torch.equal(m.wire,cell.address(cell.HALF[k],a))
                if k=="gru":
                    u=torch.randn(32,5)
                    v=torch.randn(32,9)
                    torch.testing.assert_close(m.person(u,v),cell.advance(m.person,u,v,v),atol=1e-6,rtol=0)
            with torch.no_grad():
                z,s=m.flow(x)
                yy=y.clone()
                yy.zero_()
                assert torch.equal(z,m.flow(x)[0])
                alt=x.clone()
                alt[17:]=0
                zz,ss=m.flow(alt)
                assert torch.equal(z[:17],zz[:17])and torch.equal(s[:17],ss[:17])
                z1,s1=m.flow(x[17:],s[16])
                assert torch.equal(z1,z[17:])and torch.equal(s1,s[17:])
                if a in ("private","within"):
                    new=x.clone()
                    new[x==c.d.W["bags"]]=c.d.W["coats"]
                    new[x==c.d.W["coats"]]=c.d.W["bags"]
                    nxt=m.flow(new)[0]
                    assert torch.equal(z[...,:12],nxt[...,:12]) and not torch.equal(z[...,12:],nxt[...,12:])
                    new=torch.where((x>=1)&(x<=6),1+x%6,x)
                    nxt=m.flow(new)[0]
                    assert torch.equal(z[...,12:],nxt[...,12:])and not torch.equal(z[...,:12],nxt[...,:12])
            row=step(m,opt,i,1,source)
            assert all(p.grad is not None and p.grad.norm()>0 for p in m.parameters())
            assert row["grad"]>0 and row["net"]==lib.digest(m)
        assert len(initial)==1 and len(wires)==3
    print("FLYBIND",i,"parameter, routing, time, cold start, perturbation and gradient checks passed",flush=True)


def run(h,i,k,arm,again):
    start=time.monotonic()
    assert arm in cell.FIT
    root=site(h,i,k,arm)
    root.mkdir(parents=True,exist_ok=True)
    m,opt=init(i,k,arm)
    book=account(h,i,k)
    ref=book["trace"]
    initial=lib.digest(m)
    parent=book["proof"]["last"]
    cut,final=root/"cut.pt",root/"final.pt"
    file=root/"fit.json"
    assert file.is_file()==again and not (root/"repeat.json").exists()
    if not again:
        trace=[]
        for j in range(1,N+1):
            trace.append(step(m,opt,i,j,ref[j-1]))
            if j==100:
                if not cut.exists():
                    with cut.open("xb")as fp:torch.save(lib.state(m,opt),fp)
                stored=torch.load(cut,weights_only=True)
                assert all(torch.equal(t,stored["net"][q])for q,t in m.state_dict().items())
            if j in (1,100,256,512,N):print(i,k,arm,j,round(trace[-1]["loss"],6),flush=True)
        if not final.exists():
            with final.open("xb")as fp:torch.save(m.state_dict(),fp)
        first=lib.digest(m)
        m.load_state_dict(torch.load(final,weights_only=True))
        assert lib.digest(m)==first
        proof=dict(seed=i,reader=k,arm=arm,n=m.n,width=6*m.width,steps=N,code=code(),wire=wire(m),
            start=initial,parent=parent,last=first,cut=seal(cut.read_bytes()),
            weights=seal(final.read_bytes()),rows=seal(json.dumps(trace,sort_keys=True).encode()))
        lib.save(file,dict(proof=proof,trace=trace,seconds=time.monotonic()-start))
    else:
        info=json.loads(file.read_bytes())
        p=info["proof"]
        assert p["seed"]==i and p["reader"]==k and p["arm"]==arm and p["code"]==code()
        assert p["start"]==initial and p["parent"]==parent and p["wire"]==wire(m)
        assert seal(cut.read_bytes())==p["cut"] and seal(final.read_bytes())==p["weights"]
        assert seal(json.dumps(info["trace"],sort_keys=True).encode())==p["rows"]
        lib.install(m,opt,torch.load(cut,weights_only=True))
        assert lib.digest(m)==info["trace"][99]["net"]
        assert [step(m,opt,i,j,ref[j-1])for j in range(101,111)]==info["trace"][100:110]
        m.load_state_dict(torch.load(final,weights_only=True))
        assert p["last"]==lib.digest(m)==info["trace"][-1]["net"]
        lib.save(root/"repeat.json",dict(proof=p,checked=10,seconds=time.monotonic()-start))
        print("repeat",i,k,arm,round(time.monotonic()-start,2),flush=True)


def load(h,i,k,arm):
    if arm=="full":return prior.load(h,i,k,"joint")
    r=site(h,i,k,arm)
    p,q=[json.loads((r/(name+".json")).read_bytes())["proof"]for name in ("fit","repeat")]
    assert p==q and p["arm"]==arm and q["code"]==code()and q["seed"]==i and q["reader"]==k
    assert seal((r/"final.pt").read_bytes())==q["weights"]
    m,_=init(i,k,arm)
    m.load_state_dict(torch.load(r/"final.pt",weights_only=True))
    assert lib.digest(m)==q["last"] and wire(m)==q["wire"]
    return m.eval(),q


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    h,i,mode=Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
    if mode=="check":check(h,i)
    else:
        assert mode in ("fit","repeat")
        run(h,i,sys.argv[4],sys.argv[5],mode=="repeat")
