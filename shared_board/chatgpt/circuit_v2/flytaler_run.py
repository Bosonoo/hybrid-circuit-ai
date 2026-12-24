"""FLYTALER. Reader-only learning against frozen clocks and matched contact labels."""
from pathlib import Path
import json,sys,time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flytale_run as base
from flytale_run import seal,lib,c,init,N
import flytaler_cases as d


def site(h,i,k,arm):
    assert i in (1,2,3)and arm in d.ARMS and k in c.READERS
    if arm=="plain":return base.site(h,i,k)
    return h/f"v2flytaler{i}"/arm/k


def code():
    return dict(base=base.code(),course=seal(Path(d.__file__).read_bytes()),train=seal(Path(__file__).read_bytes()))


def step(m,opt,i,j,arm,old):
    x,y,orig,(count,moved,total)=d.batch(i,j,arm)
    assert seal(orig,y)==old["stream"]and old["step"]==j
    opt.zero_grad(set_to_none=True)
    z,_=m.flow(x)
    err=c.objective(z,y)
    err.backward()
    norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,error_if_nonfinite=True,foreach=False)
    opt.step()
    return dict(step=j,loss=float(err.detach()),grad=float(norm),stream=seal(x,y),net=lib.digest(m),
                drive=seal(z),choice=seal(c.contacts(z)),parent=old["stream"],order=count,
                moved=moved,available=total,ticks=x.numel(),labels=seal(y),pauses=seal(x==0))


def check(h,i):
    import flytale_cases as g
    for k in c.READERS:
        path=base.site(h,i,k)
        _,p=base.load(h,i,k)
        rec=json.loads((path/"fit.json").read_bytes())["trace"][0]
        m,opt=init(i,k)
        assert lib.digest(m)==p["start"]
        v=step(m,opt,i,1,"plain",rec)
        assert rec.items()<=v.items()
        for arm in d.ARMS[1:]:
            m,opt=init(i,k)
            row=step(m,opt,i,1,arm,rec)
            assert row["labels"]==v["labels"]and row["ticks"]==v["ticks"]
            assert all(p.grad is not None and p.grad.norm()>0 for p in m.parameters())
    for j in (1,23,456):
        trials=[d.batch(i,j,arm)for arm in d.ARMS]
        for (a,b)in ((0,1),(2,3)):
            assert torch.equal(trials[a][0]==0,trials[b][0]==0)
        for a,b in ((0,2),(1,3)):
            for u,v in zip(trials[a][0].T,trials[b][0].T):assert torch.equal(u[u!=0],v[v!=0])
    for a,b in (("fresh","broken"),("blind","hidden")):
        for p,q in zip(d.blocks(a),d.blocks(b)):
            assert torch.equal(p[2],q[2])and len(p[0])+70==len(q[0])
            for v,w in zip(p[0].T,q[0].T):assert torch.equal(v[v!=0],w[w!=0])
            assert ((p[2][-1].reshape(-1,2,6).diff(dim=1)!=0).sum(-1)==2).all()
            x,y,t,e,z=q
            assert torch.equal(x==g.W["."],y[:,:,15]==0)
    print("FLYTALER",i,"exposure and held task checked",flush=True)


def run(h,i,k,arm,again):
    start=time.monotonic()
    assert arm!="plain"
    root=site(h,i,k,arm)
    root.mkdir(parents=True,exist_ok=True)
    p0=base.site(h,i,k)
    _,earlier=base.load(h,i,k)
    old=json.loads((p0/"fit.json").read_bytes())["trace"]
    assert seal(json.dumps(old,sort_keys=True).encode())==earlier["rows"]
    m,opt=init(i,k)
    initial=lib.digest(m)
    assert initial==earlier["start"]
    cut,final=root/"cut.pt",root/"final.pt"
    book=root/"fit.json"
    assert book.is_file()==again and not (root/"repeat.json").exists()
    if not again:
        trace=[]
        for j in range(1,N+1):
            trace.append(step(m,opt,i,j,arm,old[j-1]))
            if j==100:
                if not cut.exists():
                    with cut.open("xb")as fp:torch.save(lib.state(m,opt),fp)
                assert all(torch.equal(t,torch.load(cut,weights_only=True)["net"][q])
                           for q,t in m.state_dict().items())
            if j in (1,100,256,512,768):print(i,k,arm,j,round(trace[-1]["loss"],6),flush=True)
        if not final.exists():
            with final.open("xb")as fp:torch.save(m.state_dict(),fp)
        first=lib.digest(m)
        m.load_state_dict(torch.load(final,weights_only=True))
        assert lib.digest(m)==first
        proof=dict(seed=i,reader=k,course=arm,n=m.n,width=m.width*6,steps=N,code=code(),
            start=initial,parent=earlier["last"],last=first,cut=seal(cut.read_bytes()),
            weights=seal(final.read_bytes()),rows=seal(json.dumps(trace,sort_keys=True).encode()))
        lib.save(book,dict(proof=proof,trace=trace,seconds=time.monotonic()-start))
    else:
        info=json.loads(book.read_bytes())
        p=info["proof"]
        assert p["seed"]==i and p["reader"]==k and p["course"]==arm and p["code"]==code()
        assert p["start"]==initial and p["parent"]==earlier["last"]
        assert seal(cut.read_bytes())==p["cut"] and seal(final.read_bytes())==p["weights"]
        assert seal(json.dumps(info["trace"],sort_keys=True).encode())==p["rows"]
        lib.install(m,opt,torch.load(cut,weights_only=True))
        assert lib.digest(m)==info["trace"][99]["net"]
        assert [step(m,opt,i,j,arm,old[j-1])for j in range(101,111)]==info["trace"][100:110]
        m.load_state_dict(torch.load(final,weights_only=True))
        assert p["last"]==lib.digest(m)==info["trace"][-1]["net"]
        lib.save(root/"repeat.json",dict(proof=p,checked=10,seconds=time.monotonic()-start))
        print("repeat",i,k,arm,round(time.monotonic()-start,2),flush=True)


def load(h,i,k,arm):
    if arm=="plain":return base.load(h,i,k)
    r=site(h,i,k,arm)
    p,q=[json.loads((r/(name+".json")).read_bytes())["proof"]for name in ("fit","repeat")]
    assert p==q and p["course"]==arm and q["code"]==code()and q["seed"]==i and q["reader"]==k
    assert seal((r/"final.pt").read_bytes())==q["weights"]
    m,_=init(i,k)
    m.load_state_dict(torch.load(r/"final.pt",weights_only=True))
    assert lib.digest(m)==q["last"]
    return m.eval(),q


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    home,i,k=Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3]
    if k=="check":check(home,i)
    else:
        mode=sys.argv[5]
        assert mode in ("fit","repeat")
        run(home,i,k,sys.argv[4],mode=="repeat")
