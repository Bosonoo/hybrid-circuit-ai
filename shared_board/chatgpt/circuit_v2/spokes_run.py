"""SPOKES. Geometry of the public puzzle's 23 stations and services.
Privileged geometric decoder, used only by the examiner. CPU, frozen.
"""
import sys,shutil,time,random
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import forkline_run as f
from forkline_run import base as g,torch,c,read,sha,digest
from test_spokes_public import ARMS,SAVES


def site(home,i,a):
    assert i in (1,2,3)and a in ARMS
    return home/f"v2spokes{i}"/a


def geometry():
    rng=random.Random(c.SALT)
    seats=rng.sample(range(23),23)
    service=rng.sample(range(23),23)
    for group in c.deck():
        for x,s,y in group:assert seats[(seats.index(x)+service[s])%23]==y
    null=random.Random(773423)
    perm=torch.tensor([list(range(23))]+[null.sample(range(23),23)for j in range(63)])
    maps=[]
    for order in ([seats.index(x)for x in range(23)],service):
        ix=torch.tensor(order)
        z=(ix[:,None]-ix[None,:]).abs()
        short=torch.minimum(z,23-z)
        # Every index occurs once in the same bucket in either direction.
        ix=torch.stack([torch.nonzero(torch.triu(short,diagonal=1)==k)for k in range(1,12)])
        assert tuple(ix.shape)==(11,23,2)
        maps.append(ix)
    return perm,maps


def distance(embedding):
    assert embedding.shape==(23,32)
    e=embedding.double()
    m=(e[None]-e[:,None]).square().sum(-1)
    assert torch.isfinite(m).all()and m.diagonal().sum()==0 and m.sum()>0
    return m*(23*22/m.sum())


def structure(d,groups,p):
    x=d[p[:,groups[:,:,0]],p[:,groups[:,:,1]]]
    assert tuple(x.shape)==(64,11,23)
    assert (x.mean((1,2))-1).abs().max()<1.e-9
    denom=(x-1).square().mean((1,2))
    assert (denom-denom[0]).abs().max()<1.e-9
    z=(x.mean(2)-1).square().mean(1)
    fraction=z/denom if denom[0]>1.e-24 else torch.zeros_like(z)
    assert fraction.min()>=0 and fraction.max()<=1+1.e-9
    return [round(1000000*v.item())for v in (fraction[0],fraction[1:].mean(),fraction[1:].max())]


def profile(d,pairs):
    # Same service as this question. All answers compete, including training destinations.
    x0,s0,y0,x,s=pairs
    active=s[:,None]==s0[None]
    assert active.any(1).all()
    src=d[x[:,None],x0]
    dst=d[:,y0]
    gap=(src[:,None,:]-dst[None,:,:]).square()
    score=(gap*active[:,None,:]).sum(2)/active.sum(1)[:,None]
    best=score.topk(2,largest=False)
    code=torch.where(best.values[:,1]-best.values[:,0]>1.e-6,best.indices[:,0],23)
    return c.code(code.tolist())


def code():
    return {k:sha(Path(__file__).with_name(k+".py"))for k in
        ("spokes_run","test_spokes_public","forkline_run","grover_run","grover_cases")}


@torch.no_grad()
def run(home,i,a,phase):
    assert phase in ("exam","repeat")and shutil.disk_usage(home).free>17*2**30
    assert not any((q/".git").exists()for q in (home,*home.parents))
    start=time.monotonic()
    reader=f if a in f.MODES else g
    base=reader.site(home,i,a)
    end=read(base/"check.json")
    fit=read(base/"fit.json")
    cfg,net,opt,xs,ys=reader.make(i,a,home)if reader is f else reader.make(i,a)
    assert cfg==fit["config"]==end["config"]and end["original"]==sha(base/"fit.json")
    assert cfg["deck"]==g.DECK==c.seal(c.deck())and end["replay"]==c.seal(fit["tape"])and len(fit["tape"])==10
    assert SAVES[1:]==g.SAVES
    out=site(home,i,a)
    out.mkdir(parents=True,exist_ok=True)
    file=out/(phase+".json")
    if file.exists():
        z=read(file)["proof"]
        assert z["code"]==code()and z["check"]==sha(base/"check.json")
        return
    p,groups=geometry()
    t0,t1=(torch.tensor(c.deck()[k]).T for k in (0,1))
    pairs=(t0[0],t0[1],ys[0],t1[0],t1[1])
    assert ys[0].tolist()==list(c.labels(a if reader is g else "rc")[0])
    startnet={k:v.clone()for k,v in net.state_dict().items()}
    rows=[]
    for j in SAVES if phase=="exam"else reversed(SAVES):
        z=fit["curve"][j//25]
        if j:
            data=g.restore(base,cfg,net,opt,j)
            assert data["curve"][-1]==z
        else:
            net.load_state_dict(startnet)
            assert digest(net.state_dict())==cfg["first"]
        assert g.same(net,xs,ys,j,z)
        if reader is f:assert f.fixed(net)==cfg["fixed"]
        m=net.embedding.weight
        d=distance(m[1:24])
        q=p[1]
        measures=[structure(d,groups[0],p),structure(distance(m[24:47]),groups[1],p)]
        pron=profile(d,pairs)
        false=profile(d[q[:,None],q[None,:]],pairs)
        row=dict(step=j,model=z["model"],embedding=digest(m),monitor=z["monitor"],true=pron,scrambled=false)
        for name,values in zip(("station","service"),measures,strict=True):
            for field,v in zip(("","_null","_max"),values,strict=True):row[name+field]=v
        rows.append(row)
    rows.sort(key=lambda u:u["step"])
    proof=dict(code=code(),seed=i,arm=a,fit=end["original"],check=sha(base/"check.json"),
               deck=g.DECK,order=digest((p,groups)),data=rows)
    if phase=="repeat":assert proof==read(out/"exam.json")["proof"]
    g.save(file,dict(seconds=time.monotonic()-start,proof=proof))
    print("SPOKES",i,a,phase,rows[-1]["station"],round(time.monotonic()-start,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for item in sys.argv[3:]:
        i,a=item.split("/")
        run(Path(sys.argv[1]),int(i),a,sys.argv[2])
