"""KINSHIPR. Change a training loss only. Based on kinship_run and crewcall_run."""
from pathlib import Path
import sys,time,shutil

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kinshipr_pairs as pair
import kinship_run as k
from kinship_run import (z,c,torch,sha,read,save,restore,verify,snapshot,arrays,
                         generate,assess,digest)
from crewcall_run import F,cut


def site(home,i,a,name):
    assert i in (1,2,3) and a in ("rc","gru") and name in pair.LESSONS
    return home/f"v2kinshipr{i}"/a/name


def scripts():
    return dict(**k.scripts(), **{n:sha(Path(__file__).with_name(n+".py"))
                for n in ("kinshipr_run","kinshipr_pairs")})


def make(i,a,name):
    cfg,net,opt,x,y,sets,q,catalog,order,allcases=k.make(i,a,"islands")
    partners=pair.schedule(i,name)
    cfg.update(lesson=name,coefficient=pair.STRENGTH,matching=c.seal(partners),script=scripts())
    tagged=[]
    for (inputs,targets),p in zip(catalog,partners,strict=True):
        index=torch.tensor(p)
        assert torch.equal(targets[index],targets)
        assert torch.equal(inputs[index,4:],inputs[:,4:])
        tagged.append((inputs,targets,index))
    return cfg,net,opt,x,y,sets,q,tagged,order,allcases


def penalty(z,matched):
    actors=z[:,0,:9]
    centred=actors-actors.mean(dim=-1,keepdim=True)
    return (centred-centred[matched]).square().mean()


def learn(model,opt,teacher,y,matched,receipt):
    opt.zero_grad(set_to_none=True)
    v,_=model(teacher)
    z=v[:,5:]
    loss=F.cross_entropy(z.reshape(-1,33),y.flatten(),ignore_index=-100)
    ce=loss
    consistency=penalty(z,matched)
    loss=ce+pair.STRENGTH*consistency
    loss.backward()
    clip=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True,foreach=False)
    norm=float(clip)
    grad=digest(tuple(p.grad for p in model.parameters()))if receipt else ""
    opt.step()
    n=int(((cut(z.detach())==y)|(y<0)).all(1).sum())
    note=None
    if receipt:
        note=dict(grad=grad,net=digest(model.state_dict()),optimizer=digest(opt.state_dict()),
                  exact=n,ce=float(ce.detach()),penalty=float(consistency.detach()),loss=float(loss.detach()),norm=norm)
    return n,norm,note


def run(home,i,a,name,mode):
    assert mode in ("pilot","fit","exam","repeat")
    assert not any((q/".git").exists()for q in (home,*home.parents))
    assert shutil.disk_usage(home).free>17*2**30
    t0=time.monotonic()
    d=site(home,i,a,name)
    d.mkdir(exist_ok=True,parents=True)
    cfg,net,opt,x,y,sets,q,catalog,order,allcases=make(i,a,name)
    path=d/(mode+".json")
    if path.exists():
        assert read(path)["config"]==cfg
        print("verified prior",i,a,mode)
        return
    if mode=="pilot":
        checks=verify(net,x,y)
        first=assess(net,sets,q,0,-1,0.)
        t=time.monotonic()
        floor,peak=288,0.
        for j in range(1,111):
            n,v,_=learn(net,opt,*catalog[order[j-1]],j>100)
            floor,peak=min(floor,n),max(peak,v)
            if j==100:mid=assess(net,sets,q,100,floor,peak)
        dt=time.monotonic()-t
        projected=dt*c.N/110*1.25+120.
        outcome=int(projected<=7200)
        save(path,dict(config=cfg,seconds=dt,projected=projected,allow=outcome,
              initial=first,mid=mid,sample=checks,model=digest(net.state_dict())))
        print("KINSHIPR",i,a,name,mode,dt,projected,outcome,checks["gap"],flush=True)
        return
    starter=site(home,i,a,name)/"pilot.json"
    prelim=read(starter)
    assert prelim["config"]==cfg and prelim["allow"]
    if mode=="fit":
        at=0
        tape=[]
        seconds=[]
        curve=[assess(net,sets,q,0,-1,0.)]
        for j in reversed(c.SAVES):
            if not(d/f"step{j}.json").exists():continue
            data=restore(d,cfg,net,opt,j)
            at=j
            curve,tape,seconds=data["curve"],data["tape"],data["seconds"]
            assert assess(net,sets,q,j,curve[-1]["floor"],curve[-1]["peak"])==curve[-1]
            break
        offset=time.monotonic()
        floor,peak=288,0.
        for j in range(at+1,c.N+1):
            if j%100==1:assert time.monotonic()-t0<7200 and shutil.disk_usage(home).free>17*2**30
            n,v,receipt=learn(net,opt,*catalog[order[j-1]],100<j<=110)
            if receipt is not None:tape.append(receipt)
            floor,peak=min(floor,n),max(peak,v)
            if j%c.FREQ:continue
            curve.append(assess(net,sets,q,j,floor,peak))
            seconds.append(time.monotonic()-offset)
            floor,peak=288,0.
            if j in c.SAVES:
                snapshot(d,cfg,net,opt,j,curve,tape,seconds)
                print("KINSHIPR",i,a,name,j,curve[-1]["practice"],curve[-1]["monitor"],
                      round(sum(seconds),1),flush=True)
            offset=time.monotonic()
        assert len(tape)==10 and len(curve)==321
        assert prelim["initial"]==curve[0]and prelim["mid"]==curve[1]
        assert tape[-1]["net"]==prelim["model"]
        save(path,dict(config=cfg,pilot=sha(starter),offset=at,tape=tape,curve=curve,
                       seconds=seconds,elapsed=time.monotonic()-t0))
        return
    fit=read(d/"fit.json")
    assert fit["config"]==cfg and fit["pilot"]==sha(starter)
    data=restore(d,cfg,net,opt,100)
    assert fit["curve"][:2]==data["curve"]
    for j,receipt in enumerate(fit["tape"],101):
        _,_,candidate=learn(net,opt,*catalog[order[j-1]],True)
        assert receipt==candidate
    for j in c.SAVES:
        obj=restore(d,cfg,net,opt,j)
        row=obj["curve"][-1]
        assert fit["curve"][:1+j//c.FREQ]==obj["curve"]
        assert assess(net,sets,q,j,row["floor"],row["peak"])==row
    assert obj["tape"]==fit["tape"]
    checks=verify(net,x,y)
    splits={}
    scores={}
    for k in (range(4) if mode=="exam"else reversed(range(4))):
        part=sets[k]
        raw,_=arrays(part)
        label=z.SPLITS[k]
        splits[label]=generate(net,raw)
        scores[label]=c.tally(part,splits[label])
        if k<2:assert c.seal(splits[label])==row[label+"_path"]
    batch,_=arrays(allcases)
    chunks=[]
    for part in batch.split(432):chunks.extend(generate(net,part))
    splits["trained"]=chunks
    scores["trained"]=c.tally(allcases,splits["trained"])
    value=dict(original=sha(d/"fit.json"),replay=c.seal(fit["tape"]),checks=checks,
               cases=splits,counts=scores,decision=z.marks(fit["curve"],scores))
    if mode=="repeat":assert value==read(d/"exam.json")["proof"]
    save(path,dict(config=cfg,proof=value,elapsed=time.monotonic()-t0))
    print("KINSHIPR",i,a,name,mode,value["decision"],flush=True)


def check():
    # The new term observes only the first nine scores at the answer boundary.
    rows=pair.schedule(1,"partner")
    p=torch.tensor(rows[0])
    z0=torch.arange(288*4*33,dtype=torch.float64).reshape(288,4,33)
    assert penalty(z0,p)==0
    z0[0,0,0]+=1.
    z0.requires_grad_(True)
    cost=penalty(z0,p)
    cost.backward()
    assert abs(cost.item()-2*(8/9)/(9*288))<1e-12
    changed=torch.nonzero(z0.grad.ne(0).any(2),as_tuple=False).tolist()
    assert changed==[[0,0],[p[0].item(),0]]
    assert not z0.grad[:,:,9:].any()
    assert z0.grad.sum(2).abs().max()<1e-12
    assert torch.equal(z0.grad[0],-z0.grad[p[0]])
    for i in range(1,4):
        for a in ("rc","gru"):
            reference=k.make(i,a,"islands")
            for name in pair.LESSONS:
                obj=make(i,a,name)
                assert obj[0]["net"]==reference[0]["net"]
                assert obj[0]["deck"]==reference[0]["deck"]
                assert obj[8:]==reference[8:]
                for before,after in zip(reference[7],obj[7],strict=True):
                    assert all(torch.equal(p,q) for p,q in zip(before,after[:2],strict=True))
                v,h=obj[1](obj[3])
                r,g=reference[1](reference[3])
                assert torch.equal(v,r) and digest(h)==digest(g)
    print("KINSHIPR gradient, invariance, 12 starts and teaching schedules verified")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if sys.argv[1:]==["check"]:
        check()
    else:
        assert len(sys.argv)>3
        for arg in sys.argv[3:]:
            i,a,name=arg.split("/")
            for mode in (("pilot","fit","exam","repeat") if sys.argv[2]=="all" else [sys.argv[2]]):
                run(Path(sys.argv[1]),int(i),a,name,mode)
