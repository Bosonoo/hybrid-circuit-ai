"""ROOTPRESS. Disposable exact training replays and source/rehearsal gradient diagnostics."""
from pathlib import Path
import sys,time,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import quickclass as q
from quickclass import p,w,torch,F,fast
from test_rootpress_public import grade


def paths(home,i):
    loc=p.here(home,i,q.SPLIT)
    checkpoints=[]
    start=w.read(loc/"start.json")
    last,best,failed,checks=p.timeline(loc,start["meta"])
    assert failed>=3 and len(checks)>=4 and not (loc/"done.json").exists()
    assert [x[-1]for x in checks[-3:]]==[1,2,3]
    choices=sorted({1000,*[r[0]for r in checks[-4:]]})
    for f in sorted(loc.glob("record*.json"),key=lambda f:int(f.stem[6:])):
        label=w.read(f)
        if label["step"]in choices:checkpoints.append((f,label))
    assert [v["step"]for _,v in checkpoints]==choices
    return loc,start,checkpoints


def join(values,params):
    return torch.cat([(torch.zeros_like(v)if g is None else g.detach()).flatten()
                      for g,v in zip(values,params,strict=True)])


def geometry(net,part,x,y,state,labels):
    with torch.autocast("cuda",dtype=torch.bfloat16):
        out,_=net(x,state)
    counts=y.ne(-100).sum(1)
    cost=F.cross_entropy(out.float().flatten(0,1),y.flatten(),reduction="none",ignore_index=-100)
    a,b,c=q.objective(cost.view_as(y).sum(1),counts,labels)
    params=list(part.parameters())
    def grad(z,hold):return join(torch.autograd.grad(z,params,retain_graph=hold,allow_unused=True),params)
    ga=grad(a,True)
    gb=grad(b,True)
    gc=grad(c,False)
    return ga,gb,gc


def weights(params):
    return torch.cat([v.detach().flatten()for v in params])


def dot(x,y):
    return float((x.double()*y.double()).sum())


def inspect(net,part,opt,state,x,y,n,j,end,labels):
    params=list(part.parameters())
    ga,gb,gc=geometry(net,part,x,y,state,labels)
    before=weights(params)
    row,out=p.tick(net,part,opt,state,x,y,n+1,j,end,labels)
    disp=before-weights(params)
    gap=gc-ga*p.MIX-gb*(1-p.MIX)
    squares=dict(aa=dot(ga,ga),bb=dot(gb,gb),cc=dot(gc,gc),ab=dot(ga,gb),ac=dot(ga,gc),
                 dd=dot(disp,disp),ad=dot(ga,disp),bd=dot(gb,disp),cd=dot(gc,disp),
                 ee=dot(gap,gap),ww=dot(before,before))
    assert all(math.isfinite(x)for x in squares.values())
    assert abs(math.sqrt(squares["cc"])-row["norm"])<.0001*max(1,row["norm"])
    return row,out,squares


def run(private,home,i,phase):
    assert phase in ("exam","repeat")
    start=time.monotonic()
    folder=home/f"v2rootpress{i}"
    folder.mkdir(exist_ok=True)
    dest=folder/f"{phase}.json"
    scripts={k:w.digest(Path(__file__).with_name(k+".py"))for k in ("rootpress_run","quickclass",
                "test_rootpress_public","blueleaf_train")}
    if dest.exists():
        assert w.read(dest)["proof"]["scripts"]==scripts
        return
    loc,origin,paths0=paths(home,i)
    meta=origin["meta"]
    heat=[p.guard(home)]
    net,part,fixed=p.base(home,i)
    fast.enable()
    source,dev,ret,back=p.material(private,home,i,q.SPLIT)
    assert p.specification(home,i,q.SPLIT,fixed,back)==meta
    net.train()
    actual={r["window"]:r for f in loc.glob("record*.json")for r in w.read(f)["history"]}
    rows=[]
    steps=[]
    for f,mark in paths0[::(-1 if phase=="repeat"else 1)]:
        heat.append(p.guard(home))
        n,j=mark["window"],mark["step"]
        end=source.windows
        opt=torch.optim.Adam(part.parameters(),lr=p.STEP,foreach=False)
        tail=p.resume(loc,n,meta,net,part,opt)
        used=0
        count=min(25,end-n)
        x,y,sizes=p.chunks(source,ret,n,j,count)
        for m in range(count):
            if not sizes[m]:
                r,tail=p.tick(net,part,opt,tail,x[m],y[m],n+1,j,end,0)
            else:
                r,tail,squares=inspect(net,part,opt,tail,x[m],y[m],n,j,end,sizes[m])
                rows.append(dict(seed=i,base=mark["step"],**r,**squares,verified=int(n+1 in actual)))
                used+=1
            n,j=r["window"],r["step"]
            if n in actual:assert actual[n]==r,(i,n,"history mismatch")
            if used==12:break
        assert used==12 and w.flat(net,part)==fixed
        steps.append(dict(seed=i,base=mark["step"],ticket=w.digest(f),restart=mark["proof"],last=n,
                     result=p.proof(part,opt,tail),windows=n-mark["window"],used=used))
        print(i,phase,mark["step"],used,round(time.monotonic()-start,2),flush=True)
    steps.sort(key=lambda z:z["base"])
    rows.sort(key=lambda z:z["window"])
    stats,verdict=grade(rows,steps)
    proof=dict(seed=i,scripts=scripts,parent=w.stamp(meta),starts=steps,rows=rows,stats=stats,decision=verdict)
    if phase=="repeat":assert w.read(folder/"exam.json")["proof"]==proof
    p.note(dest,dict(proof=proof,seconds=time.monotonic()-start,heat=heat))
    print(verdict,flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),sys.argv[4])
