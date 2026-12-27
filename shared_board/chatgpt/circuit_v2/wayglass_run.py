"""WAYGLASS. Two controls for station identity sharing on the tiny reference.
Source learners, step, conditions and every replay from grover_run.py.
"""
from pathlib import Path
import time,sys,random,csv,shutil,math,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import grover_run as g
from grover_run import c,torch,nn,F,digest,sha,step,same,test,read,save,restore,assess

SAVES=(100,8000,16000,24000,32000)
HERE=Path(__file__).resolve().parent
MODES=("split","cross")


def permutation():
    r=random.Random(9527461)
    pool=list(range(c.N))
    while True:
        r.shuffle(pool)
        if all(i!=j for i,j in enumerate(pool)):return pool


class Split(nn.Module):
    def __init__(self,net,fam):
        super().__init__()
        self.body=net
        self.fam=fam
        self.reply=nn.Parameter(net.embedding.weight[1:24].detach().clone())

    def forward(self,x,state=None):
        n=self.body
        if self.fam=="rc":
            v,state=n.sense(x,state)
            z=v[:,-1]
        else:
            v,state=n.layer(n.embedding(x)*math.sqrt(32),state)
            z=g.b.norm(n.project(v[:,-1]))
        return F.linear(z,self.reply),state


def folder(home,i,f,a):
    assert i in (1,2,3)and f in ("rc","gru")and a in MODES
    return home/f"v2wayglass{i}"/f/a


def first(i,f):
    with (HERE/"metrics"/"grover_fits_001.csv").open(encoding="utf-8")as handle:
        refs=[r for r in csv.DictReader(handle)if r["arm"]==f and int(r["seed"])==i]
    assert len(refs)==1
    return refs[0]


def make(i,f,a):
    cfg,net,_,xs,ys=g.make(i,f)
    ref=first(i,f)
    for k in ("first","embedding","train","version","deck","parameters"):assert str(cfg[k])==ref[k],k
    assert g.c.seal(cfg["scripts"])==ref["code"]
    before=g.test(net,xs,ys,0)
    assert before["model"]==ref["first"]
    with torch.no_grad():old=net(xs[0])[0]
    if a=="split":
        net=Split(net,f)
        assert net.reply.data_ptr()!=net.body.embedding.weight[1:24].data_ptr()
        assert torch.equal(old,net(xs[0])[0])
        F.cross_entropy(net(xs[0])[0],ys[0]).backward()
        assert net.reply.grad.norm()>0 and net.body.embedding.weight.grad[1:24].norm()>0
        net.zero_grad(set_to_none=True)
    else:
        assert a=="cross"
        perm=torch.tensor(permutation())
        assert sorted(perm.tolist())==list(range(23))
        for x in xs:
            v=x[:,0]
            z=perm[v-1]+1
            assert (z!=v).all()and torch.equal(torch.bincount(z),torch.bincount(v)[torch.cat([torch.tensor([0]),perm.argsort()+1])])
            v.copy_(z)
        assert not torch.equal(old,net(xs[0])[0])
    amount=g.b.count(net)
    assert amount==cfg["parameters"]+736*(a=="split")
    opt=torch.optim.AdamW(net.parameters(),lr=.003,weight_decay=.2,foreach=False)
    proof=dict(seed=i,arm=a,family=f,prior=ref["again"],original=cfg["first"],base=before["practice_trace"],
            start=digest(net.state_dict()),n=amount,values=cfg["states"],x=digest(xs),y=digest(ys),
            perm=c.seal(permutation()),recipe=c.seal(cfg),course=cfg["deck"],
            scripts=dict(**cfg["scripts"],wayglass_run=sha(Path(__file__))))
    return proof,net,opt,xs,ys

def run(home,i,f,a,phase):
    assert phase in ("fit","check")
    assert not any((q/".git").exists()for q in (home,*home.parents))
    assert shutil.disk_usage(home).free>17*2**30
    t0=time.monotonic()
    d=folder(home,i,f,a)
    d.mkdir(parents=True,exist_ok=True)
    cfg,net,opt,xs,ys=make(i,f,a)
    out=d/(phase+".json")
    if out.exists():
        assert read(out)["config"]==cfg
        if phase=="check":assert read(out)["original"]==sha(d/"fit.json")
        print("already checked",phase,i,a,flush=True)
        return
    offset=0
    durations=[]
    tape=[]
    if phase=="fit":
        curve=[dict(**test(net,xs,ys,0),peak=0.,floor=-1)]
        for j in reversed(SAVES):
            if not (d/f"step{j}.json").exists():continue
            z=restore(d,cfg,net,opt,j)
            curve,tape,durations=z["curve"],z["tape"],z["seconds"]
            assert same(net,xs,ys,j,curve[-1])
            offset=j
            break
        stamp=time.monotonic()
        peak=0.
        floor=300
        for j in range(offset+1,c.TOTAL+1):
            loss,size,count=step(net,opt,xs[0],ys[0])
            peak=max(peak,size)
            floor=min(floor,count)
            if 100<j<=110:tape.append(dict(step=j,loss=loss,grad=size,net=digest(net.state_dict()),optimizer=digest(opt.state_dict())))
            if j%25==0:
                curve.append(dict(**test(net,xs,ys,j),peak=peak,floor=floor))
                peak=0.
                floor=300
                durations.append(time.monotonic()-stamp)
                stamp=time.monotonic()
            if j in SAVES:
                assert time.monotonic()-t0<7200
                assert shutil.disk_usage(home).free>17*2**30
                params=net.state_dict()
                adam=opt.state_dict()
                ticket=save(d/f"step{j}.pt",dict(params=params,opt=adam,random=torch.get_rng_state(),
                        curve=curve,tape=tape,seconds=durations))
                save(d/f"step{j}.json",dict(step=j,config=c.seal(cfg),net=digest(params),opt=digest(adam),
                        file=ticket,curve=c.seal(curve)))
            if j in (100,110)or j%8000==0:
                print("WAYGLASS",i,f,a,j,curve[-1]["practice"],curve[-1]["monitor"],round(time.monotonic()-t0,1),flush=True)
        assert len(curve)==1281 and len(tape)==10
        save(out,dict(config=cfg,offset=offset,curve=curve,tape=tape,durations=durations,elapsed=time.monotonic()-t0))
    else:
        fit=read(d/"fit.json")
        assert fit["config"]==cfg
        obj=restore(d,cfg,net,opt,100)
        assert obj["curve"]==fit["curve"][:5]and same(net,xs,ys,100,obj["curve"][-1])
        for j,z in enumerate(fit["tape"],101):
            a1,a2,_=step(net,opt,xs[0],ys[0])
            assert z==dict(step=j,loss=a1,grad=a2,net=digest(net.state_dict()),optimizer=digest(opt.state_dict()))
        for j in SAVES[1:]:
            z=restore(d,cfg,net,opt,j)
            assert z["curve"]==fit["curve"][:1+j//25]and same(net,xs,ys,j,z["curve"][-1])
        verdict=assess(net,xs[2],ys[2],"reserved")
        score=c.measure(fit["curve"],verdict["reserved"])
        save(out,dict(config=cfg,original=sha(d/"fit.json"),result=score,stability=c.stability(fit['curve'],score),exam=verdict,replay=c.seal(fit["tape"]),
                      elapsed=time.monotonic()-t0))
        print("WAYGLASS",i,f,a,score,c.stability(fit["curve"],score),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for spec in sys.argv[3:]:
        i,f,a=spec.split("/")
        run(Path(sys.argv[1]),int(i),f,a,sys.argv[2])
