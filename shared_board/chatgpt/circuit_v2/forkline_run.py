"""FORKLINE. Reuse GROVER's data, scan, seeds and deterministic replay. Freeze selected parameters."""
from pathlib import Path
import sys,shutil,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import grover_run as base
from grover_run import torch,c,sha,read,digest,SAVES,save,test,same,step,assess,restore
MODES=("last","letters","body","gru_body")


def site(home,i,a):
    assert i in (1,2,3)and a in MODES
    return home/f"v2forkline{i}"/a


def scripts():
    return dict(base.scripts(),forkline_run=sha(Path(__file__)))


def fixed(net):
    return digest({k:v for k,v in net.named_parameters()if not v.requires_grad})


def make(i,a,home):
    assert a in MODES
    mode="gru"if a=="gru_body"else "rc"
    cfg,net,_,xs,ys=base.make(i,mode)
    loc=base.site(home,i,mode)
    ref=read(loc/"check.json")
    assert ref["config"]==cfg and ref["original"]==sha(loc/"fit.json")
    assert ref["result"]["delayed"]==1 and ref["exam"]["reserved"]==ref["result"]["reserved"]
    for k,v in net.named_parameters():
        if k.startswith("embedding."):v.requires_grad_(a=="letters")
        elif k.startswith("layers.0."):v.requires_grad_(a=="body")
    group=[v for v in net.parameters()if v.requires_grad]
    opt=torch.optim.AdamW(group,lr=.003,weight_decay=.2,foreach=False)
    count=sum(v.numel()for v in group)
    assert count==dict(last=10304,letters=11840,body=20608,gru_body=20864)[a]
    assert digest(net.state_dict())==cfg["first"]
    signature=dict(cfg,arm=a,source=sha(loc/"check.json"),fixed=fixed(net),active=count,scripts=scripts())
    return signature,net,opt,xs,ys


def run(home,i,a,phase):
    assert phase in ("fit","check")
    assert not any((q/".git").exists()for q in (home,*home.parents))
    assert shutil.disk_usage(home).free>17*2**30
    t0=time.monotonic()
    d=site(home,i,a)
    d.mkdir(parents=True,exist_ok=True)
    cfg,net,opt,xs,ys=make(i,a,home)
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
                assert shutil.disk_usage(home).free>17*2**30
                assert fixed(net)==cfg['fixed']
                params=net.state_dict()
                adam=opt.state_dict()
                ticket=save(d/f"step{j}.pt",dict(params=params,opt=adam,random=torch.get_rng_state(),
                        curve=curve,tape=tape,seconds=durations))
                save(d/f"step{j}.json",dict(step=j,config=c.seal(cfg),net=digest(params),opt=digest(adam),
                        file=ticket,curve=c.seal(curve)))
            if j in (100,110)or j%4000==0:
                print("FORKLINE",i,a,j,curve[-1]["practice"],curve[-1]["monitor"],round(time.monotonic()-t0,1),flush=True)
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
            assert fixed(net)==cfg["fixed"]
        verdict=assess(net,xs[2],ys[2],"reserved")
        score=c.measure(fit["curve"],verdict["reserved"])
        save(out,dict(config=cfg,original=sha(d/"fit.json"),result=score,stability=c.stability(fit['curve'],score),exam=verdict,replay=c.seal(fit["tape"]),
                      elapsed=time.monotonic()-t0))
        print("FORKLINE",i,a,score,c.stability(fit["curve"],score),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for spec in sys.argv[3:]:
        i,a=spec.split("/")
        run(Path(sys.argv[1]),int(i),a,sys.argv[2])
