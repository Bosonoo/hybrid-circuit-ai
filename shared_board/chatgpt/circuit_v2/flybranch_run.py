"""FLYBRANCH. A test of pooling two inputs within each unit, no measured data."""
import sys,json,math,time
from pathlib import Path
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flyloop_run as f
from flyloop_exam import seal,angles

CONFIG={"separate":(1.,.04),"pooled":(.5,.04),"shallow":(.5,.02),"blend":(.75,.04)}
EXTRA={"pooled_now":(.5,.04),"no_floor":(1.,0.)}
OLD=f.models.ARMS
FRESH={"turn":20,"quick":16,"slowturn":24}
REF="controls"


class Branch(f.models.Loop):
    def flow(self,x,s=None,setting=None):
        q,b=setting or self.config
        if s is None:s=x.new_zeros(x.shape[1],self.width)
        g=self.switch(x[...,2:]).sigmoid()
        dt=x[...,6:]
        u=torch.exp(4*(x[...,:2]@self.phi.T-1))
        drive=3*g[...,0:1]*u
        rates=torch.cat((.25+2*g[...,5:6],.10+1.5*g[...,6:7],1+2*g[...,8:9]),-1)
        p,k,h=s.split([18,30,1],dim=1)
        beta=-torch.expm1(-dt*rates)
        outs,states=[],[]
        for z,i,r in zip(g.unbind(),drive.unbind(),beta.unbind()):
            back=2.5*z[:,1:2]*(k@self.ret.T)
            left=(q*i+(1-q)*back-b).relu()
            right=((1-q)*i+q*back-b).relu()
            P=(left+right-2*z[:,3:4]*h).relu().tanh()
            K=(2.5*z[:,2:3]*(p@self.outward.T)-2*z[:,4:5]*h).relu().tanh()
            H=.5*(p.mean(-1,True)+k.mean(-1,True))
            p=p+r[:,0:1]*(P-p)
            k=k+r[:,1:2]*(K-k)
            h=h+r[:,2:3]*(H-h)
            states.append(torch.cat((p,k,h),1))
            outs.append((12/18)*z[:,7:8]*z[:,9:10]*(p@self.phi))
        return torch.stack(outs),torch.stack(states)


def init(i,kind):
    torch.manual_seed(210623+i)
    m=Branch("local",i)
    m.config=CONFIG[kind]
    return m,torch.optim.Adam(m.parameters(),lr=.015,foreach=False)


def site(root,i,kind):
    assert i in (1,2,3) and kind in [REF,*CONFIG]
    return root/f"v2flybranch{i}"/kind


def batches(name):
    if name not in FRESH:
        return f.c.decks(1,schedule=name)
    x,y,m=f.c.decks(1,schedule="long")
    a,b,e,d,n=m["bounds"]
    phi=math.pi/48
    mat=torch.tensor([[math.cos(phi),math.sin(phi)],[-math.sin(phi),math.cos(phi)]])
    cue=x[...,2]==1
    fired=(x[...,:2]@mat)
    y=y@mat
    r=np.random.default_rng(881247)
    initial=r.uniform(0,math.tau,x.shape[1]//2)
    speed=r.uniform(.16,.59,x.shape[1]//2)*r.choice([-1.,1.],x.shape[1]//2)
    times=np.arange(n,dtype=float)
    mid=(d+e)//2
    t=np.where(times>mid,2*mid-times,times)
    theta=(initial+t[:,None]*speed).repeat(2,axis=1)
    light=torch.tensor(np.stack([np.cos(theta),np.sin(theta)],-1),dtype=x.dtype)
    x[...,:2]=torch.where(cue[...,None],fired,light)
    x[...,6]=FRESH[name]/20
    m["ms"]=FRESH[name]*n
    assert torch.equal(x[e:,::2],x[e:,1::2])
    assert torch.allclose(x[:a,:,:2],y[:a],atol=1e-6)
    assert torch.allclose(x[cue][:,:2],y[cue],atol=1e-6)
    assert torch.allclose(y[:,::2],-y[:,1::2],atol=1e-6)
    return x,y,m


def masks(v):
    return "x"+np.packbits(v,bitorder="little").tobytes().hex()


def measure(out,y,m):
    z=out.double().numpy()
    w=y.double().numpy()
    assert np.isfinite(z).all()
    a,b,c,d,n=m["bounds"]
    amp=np.linalg.norm(z,axis=-1)
    ang=angles(z,w)
    active=np.linalg.norm(w,axis=-1)>.5
    right=(amp>=.5)&(amp<=1.5)&(ang<=15)
    off=amp<=.15
    ok=np.where(active,right,off)
    final=ok[-3:].all(0)
    final[256:384]&=off[d-2:d,256:384].all(0)
    stopped=off[b:,-128:]
    three=stopped[2:]&stopped[1:-1]&stopped[:-2]
    hiss=(np.maximum.accumulate(three,axis=0)[:-1]&~stopped[3:]).any(0)
    return dict(hash=seal(out),success=[masks(v) for v in final.reshape(4,128)],
            responded=masks(three[:c-b-2].any(0)),again=masks(hiss),never=masks(~three.any(0)),
            oldmiss=[int(q.size-q.sum()) for q in np.split(ok[a:-3],4,axis=1)])


def parent(root,i,a):
    p=f.site(root,i,a)
    path=p/"replay.json"
    proof=json.loads(path.read_bytes())["proof"]
    assert proof==json.loads((p/"fit.json").read_bytes())["proof"]
    assert proof["scripts"]==f.scripts() and proof["final"]==seal((p/"final.pt").read_bytes())
    m=f.models.create(a,i)
    m.load_state_dict(torch.load(p/"final.pt",weights_only=True,map_location="cpu")["net"])
    assert f.digest(m)==proof["last"]
    return m,proof,seal(path.read_bytes())


@torch.no_grad()
def assess(model,kind,reverse,ref=None):
    v={}
    model.eval()
    for name in sorted([*f.c.SCHEDULES,*FRESH],reverse=reverse):
        x,y,m=batches(name)
        out,s=model.flow(x)
        deck=seal(x,y)
        if ref and name not in FRESH:
            old=ref["stats"][name]
            assert old["deck"]==deck and old["standard"]==seal(out,s)
        predictions={kind:measure(out,y,m)}
        if kind=="separate":
            for label,setting in EXTRA.items():
                q,_=model.flow(x,setting=setting)
                predictions[label]=measure(q,y,m)
        v[name]=dict(deck=deck,answers=predictions,ms=m["ms"],ticks=len(x))
    return v


def check(i):
    m=init(i,"separate")[0]
    p=f.models.create("local",i)
    assert f.digest(m)==f.digest(p)
    x,_,_=f.c.decks(i,49)
    direct=p.flow(x)
    test=m.flow(x,setting=EXTRA["no_floor"])
    assert all(torch.equal(d,t) for d,t in zip(direct,test))
    z=x.clone()
    z[11:,:,:2]*=-1
    for kind in CONFIG:
        w,_=init(i,kind)
        out,h=w.flow(x)
        assert torch.equal(w.flow(z)[0][:10],out[:10])
        out.square().mean().backward()
        assert all(torch.isfinite(v.grad).all() for v in w.parameters())
    for name in FRESH:
        xx,yy,meta=batches(name)
        assert (xx[0,:,:2]@x[0,:,:2].T).abs().max()<.999
        ideal=measure(yy,yy,meta)
        assert ideal["success"]==["x"+"ff"*16]*4 and ideal["again"]=="x"+"00"*16
    print("FLYBRANCH fixtures",i,"ok",flush=True)


def run(root,i,kind,phase):
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if phase=="check":
        return check(i)
    assert phase in ("fit","replay") and not sys.flags.optimize
    p=site(root,i,kind)
    p.mkdir(exist_ok=True,parents=True)
    file=p/(phase+".json")
    at=p/"s100.pt"
    frozen=p/"s384.pt"
    src=seal(Path(__file__).read_bytes())
    if file.exists():
        assert json.loads(file.read_bytes())["proof"]["src"]==src
        return
    t=time.monotonic()
    rev=phase=="replay"
    prev=json.loads((p/"fit.json").read_bytes()) if rev else None
    proof=dict(seed=i,kind=kind,src=src,base=f.scripts(),rows={},engine=str(torch.__version__))
    if kind==REF:
        for a in sorted(OLD,reverse=rev):
            model,q,r=parent(root,i,a)
            proof["rows"][a]=dict(parent=r,last=q["last"],exam=assess(model,a,rev,q))
        trace=[]
    else:
        _,local,identity=parent(root,i,"local")
        m,opt=init(i,kind)
        assert f.digest(m)==local["start"]
        if not rev:
            trace=[]
            assert not at.exists() and not frozen.exists()
            for j in range(1,385):
                result=f.step(m,opt,i,j)
                trace.append(result)
                if j==100:
                    with torch.no_grad():
                        obs,carry=f.cut_probe(m,i)
                        probe=f.finish(m,i,obs,carry)
                    with at.open("xb") as fp:
                        torch.save(dict(obs=obs,carry=carry,**f.state(m,opt)),fp)
            with frozen.open("xb") as fp:
                torch.save(m.state_dict(),fp)
        else:
            earlier=prev["proof"]
            assert earlier["src"]==src and earlier["middle"]==seal(at.read_bytes())
            assert earlier["checkpoint"]==seal(frozen.read_bytes())
            trace=prev["training"]
            loaded=torch.load(at,map_location="cpu",weights_only=True)
            f.install(m,opt,loaded)
            assert f.digest(m)==trace[99]["net"]
            with torch.no_grad():
                probe=f.finish(m,i,loaded["obs"],loaded["carry"])
            for j in range(101,111):
                assert f.step(m,opt,i,j)==trace[j-1]
            m.load_state_dict(torch.load(frozen,map_location="cpu",weights_only=True))
        course=seal(bytes.fromhex("".join(z["demo"] for z in trace)))
        assert course==local["course"] and f.digest(m)==trace[383]["net"]
        proof.update(probe=probe,course=course,middle=seal(at.read_bytes()),
            checkpoint=seal(frozen.read_bytes()),start=local["start"])
        proof["rows"][kind]=dict(parent=identity,last=f.digest(m),exam=assess(m,kind,rev))
    if rev:assert proof==prev["proof"]
    f.save(file,dict(proof=proof,training=[] if rev else trace,elapsed=time.monotonic()-t))
    print("FLYBRANCH",i,kind,phase,round(time.monotonic()-t,1),flush=True)


if __name__=="__main__":run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],sys.argv[4])
