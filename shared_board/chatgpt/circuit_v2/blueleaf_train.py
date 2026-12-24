"""BLUELEAF. One request stream per lane. Updates and windows are separate counters.

Invoke check on each seed first. Run pre then block in *separate* processes.
A block stops at the next thousand updates or file end. An integer cap limits
the number of blocks in this invocation. At a plateau the loop stops for review.
"""
from pathlib import Path
import math
import sys
import time
import random
import os
sys.path.insert(0,str(Path(__file__).resolve().parent))
import worldschool_train as t
from worldschool_train import base,w,b,fast,guard,note,safe,detach,proof,F,torch,np
import blueleaf_schedule as data
from blueleaf_schedule import pages,src
SPAN=256
BLOCK=1000
STEP=.00005
FLOOR=.00001
MIX=.75
PRACTICE=4576619
TAGS=("many","varied")


def here(home,seed,split):
    assert seed in (1,2,3)
    assert split in (*data.FILES,"parent")
    return home/f"v2blueleaf{seed}"/split


def previous(home,seed):
    d=here(home,seed,data.FILES[0])
    p=d/"done.json"
    h=w.read(p)
    assert h["seed"]==seed and h["status"]=="complete" and h["windows"]==h["window"]
    assert h["final"]==w.digest(d/f"record{h['window']}.json")
    return d,h["window"],w.digest(p)


def validation(home,seed):
    rec=here(home,seed,"parent").parent/"calibration.json"
    f=w.read(rec)
    assert f["reference"]==w.PARENTS[seed-1] and f["seed"]==seed and f["prior"]==t.QUICK
    assert f["program"]==w.digest(Path(__file__).with_name("blueleaf_check.py"))
    assert f["core"]==w.stamp(w.code())
    return w.digest(rec)


def material(private,home,seed,split):
    manifest,rows,bank=data.read(private,split)
    source,verify=data.course(private,split,seed)
    sel=data.proofs(private,split)
    lanes,ends=data.distribute(rows,sel["dev"],12)
    dev=data.Stream(bank,rows,lanes)
    assert source.windows==verify["summary"]["windows"]
    assert len(sel["dev"])==sum(map(len,lanes))==192
    selected=rows[sel["dev"]].astype(np.int64)
    assert (selected[:,5]==1).all()
    assert not set(sel["dev"]).intersection(sel["train"])
    assert len(set(row[6:8].tobytes()for row in selected))==192
    devstats=dict(active=int(selected[:,2].sum()),visits=len(selected),
                  labels=int((selected[:,2]-selected[:,3]-1).sum()),windows=dev.windows)
    # Paths are independent. Reconstruct every held history and its final target mask.
    x,y=dev.batch(0,dev.windows)
    for lane,group in enumerate(dev.plans):
        pos=0
        for _,p,l,k,_,fold in group:
            assert fold==1 and bank[p+k]==2 and bank[p+l-1]==3
            seq=x[:,lane].reshape(-1)[pos:pos+l]
            ans=y[:,lane].reshape(-1)[pos:pos+l]
            assert np.array_equal(seq,bank[p:p+l]) and (ans[:k]==-100).all()
            assert np.array_equal(ans[k:-1],seq[k+1:]) and ans[-1]==-100
            pos+=l
    assert sum(ends)==devstats["active"] and devstats["visits"]==192
    tensors=[]
    checks={}
    for a,arm in enumerate(TAGS):
        _,course,x,y=t.load(home,seed,arm)
        aseed=PRACTICE+seed+155*a+705*data.FILES.index(split)
        r=random.Random(aseed)
        ids=[]
        length=x.numel()//SPAN
        while len(ids)<source.windows:
            sub=list(range(length))
            r.shuffle(sub)
            ids+=sub
        ids=ids[:source.windows]
        checks[arm]=dict(course=w.stamp(course),order=w.stamp(ids),shuffle=aseed,length=length)
        tensors.append((torch.tensor(ids),torch.stack([q.view(-1,SPAN)for q in (x,y)])))
    backing=dict(shuffled=checks,counts=sel["counts"],plan=verify,source=w.stamp(manifest),
                 dev=devstats,selection=data.seal(sel),entry=validation(home,seed))
    return source,dev,tensors,backing


def specification(home,seed,split,fixed,backing):
    previous_hash=previous(home,seed)[2] if split=="chat"else None
    programs={k:w.digest(Path(__file__).with_name(k+".py"))for k in (
        "blueleaf_stream","blueleaf_pages","blueleaf_cases","blueleaf_schedule","blueleaf_train",
        "quickstep","worldschool_clock","worldschool_train","seafold_trial")}
    return dict(programs=programs,release=src.REV,check=t.QUICK,code=w.stamp(w.code()),backing=backing,
                seed=seed,file=split,parent=w.PARENTS[seed-1],previous=previous_hash,fixed=fixed,
                amount=w.AMOUNT,active=w.CHANGE,values=28197,version=str(torch.__version__),
                teacher="final response",rate=STEP,end_rate=FLOOR,ramp=50,cosine="position",
                mix=MIX,clip=1.,width=12,span=SPAN,optimizer="Adam",arithmetic="bf16",
                targets=backing["plan"]["summary"]["labels"])


def tensors(a):
    return torch.from_numpy(a).to(device="cuda",dtype=torch.long)


@torch.no_grad()
def evaluate(net,dev,home):
    net.eval()
    carry=net.initial(dev.n)
    assert dev.n==12
    losses=[]
    hits=labels=0
    exact=0
    marks=[]
    start=time.monotonic()
    for i in range(0,dev.windows,32):
        guard(home)
        x,y=map(tensors,dev.batch(i,min(32,dev.windows-i)))
        for a,batch in zip(x,y,strict=True):
            z,carry=net(a,carry)
            assert torch.isfinite(z).all()
            mask=batch.ne(-100)
            n=mask.sum().item()
            # Use the full distribution, no output restrictions or word ranking.
            ce=F.cross_entropy(z.float().flatten(0,1),batch.flatten(),reduction="none",ignore_index=-100)
            value=ce.double().sum().item()
            correct=(z.argmax(-1)==batch).sum().item()
            if n:marks.append([n,value,correct])
            hits+=correct
            labels+=n
            losses.append(value)
            exact+=int((a==0).sum())
    assert labels>0 and exact>=192
    seconds=time.monotonic()-start
    net.train()
    return dict(nll=math.fsum(losses)/labels,labels=labels,correct=hits,windows=dev.windows,
                proof=w.stamp(marks)),seconds


def chunks(source,ret,n,j,count):
    x,y=map(tensors,source.batch(n,count))
    index=j
    # Rehearsal advances on updates. Empty source windows move the circuit
    # without teaching the rehearsal twice.
    valid=y.ne(-100).sum((1,2)).cpu().tolist()
    ids=[]
    for u in valid:
        ids.append(index)
        index+=int(u>0)
    extra=[q[:,order[ids]].cuda()for order,q in ret]
    left,right=torch.stack(extra,2)
    assert left.shape==right.shape==(count,2,SPAN)
    return torch.cat((x,left),1),torch.cat((y,right),1),valid


def tick(net,part,opt,carry,x,y,n,u,end,labels):
    opt.zero_grad(set_to_none=True)
    if not labels:
        with torch.no_grad(),torch.autocast("cuda",dtype=torch.bfloat16):
            _,carry=net(x,carry)
        return dict(window=n,step=u,labels=0),detach(carry)
    j=u+1
    lr=min(1.,j/50)*(FLOOR+(STEP-FLOOR)*.5*(1+math.cos(math.pi*max(0.,(n-50)/(end-50)))))
    opt.param_groups[0]["lr"]=lr
    with torch.autocast("cuda",dtype=torch.bfloat16):
        out,tail=net(x,carry)
    counts=y.ne(-100).sum(1)
    cost=F.cross_entropy(out.float().flatten(0,1),y.flatten(),reduction="none",ignore_index=-100)
    total=cost.view_as(y).sum(1)
    source=total[:10].sum()/labels
    rehearsal=(total[10:]/counts[10:]).mean()
    risk=source*MIX+rehearsal*(1-MIX)
    risk.backward()
    norm=torch.nn.utils.clip_grad_norm_(part.parameters(),1.,foreach=False,error_if_nonfinite=True)
    if j in (1,100,101,110) or j%BLOCK==0:
        assert all(p.grad is None for p in net.parameters()if not p.requires_grad)
        assert all(any(p.grad is not None and p.grad.abs().max().item()>0 for p in layer.parameters())
                   for layer in part.children())
    opt.step()
    state=detach(tail)
    a,c,e,g=torch.stack((risk.detach(),source.detach(),rehearsal.detach(),norm)).cpu().tolist()
    receipt=dict(window=n,step=j,labels=labels,loss=a,source=c,rehearsal=e,norm=g,rate=lr,
                 old_labels=int(counts[10:].sum()))
    assert all(math.isfinite(v)for v in receipt.values())
    if 100<=j<=110 or j==1:
        receipt["proof"]=proof(part,opt,state)
    return receipt,state


def record(place,meta,net,part,opt,carry,n,j,last,history,elapsed,heat,dev,done):
    assert 0<n<=meta["backing"]["plan"]["summary"]["windows"]
    assert len(history)==n-last["window"] and j==last["step"]+sum(z["labels"]>0 for z in history)
    bank=place/f"carry{n}.pt"
    config=w.stamp(meta)
    pck=dict(window=n,step=j,spec=config,layer=part.state_dict(),optimizer=opt.state_dict(),
             state=carry,cpu=torch.get_rng_state(),gpu=torch.cuda.get_rng_state())
    file=safe(bank,lambda f:torch.save(pck,f))
    vid=dict(window=n,step=j,config=config,file=file,part=w.flat(part),writer=w.flat(net),
             proof=proof(part,opt,carry),prior=last["record"],start=last["window"],
             covered=done,targets=last["targets"]+sum(z["labels"]for z in history),
             history=history,seconds=elapsed,heat=heat,peak=torch.cuda.max_memory_allocated(),
             eval=dev)
    assert w.flat(net,part)==meta["fixed"]
    stamp=note(place/f"record{n}.json",vid)
    return dict(window=n,step=j,record=stamp,targets=vid["targets"])


def resume(place,n,meta,net,part,opt):
    r=w.read(place/f"record{n}.json")
    assert r["config"]==w.stamp(meta)and r["window"]==n
    p=place/f"carry{n}.pt"
    assert r["file"]==w.digest(p)
    v=torch.load(p,map_location="cpu",weights_only=True)
    assert v["spec"]==r["config"] and v["window"]==n and v["step"]==r["step"]
    part.load_state_dict(v["layer"],strict=True)
    assert w.flat(part)==r["part"]and w.flat(net)==r["writer"]
    opt.load_state_dict(v["optimizer"])
    tail=tuple(tuple(z.cuda()for z in group)for group in v["state"])
    assert proof(part,opt,tail)==r["proof"]
    torch.set_rng_state(v["cpu"])
    torch.cuda.set_rng_state(v["gpu"])
    return tail


def timeline(place,meta):
    best=math.inf
    failed=0
    checks=[]
    s=place/"start.json"
    last=dict(window=0,step=0,record=w.digest(s),targets=0)
    dev=w.read(s)["dev"]["scores"]
    assert w.read(s)["meta"]==meta
    best=dev["nll"]
    for p in sorted(place.glob("record[0-9]*.json"),key=lambda z:int(z.stem[6:])):
        r=w.read(p)
        assert r["config"]==w.stamp(meta) and r["prior"]==last["record"] and r["start"]==last["window"]
        assert r["window"]==last["window"]+len(r["history"]) and r["window"]==int(p.stem[6:])
        assert r["targets"]==last["targets"]+sum(z["labels"]for z in r["history"])
        assert r["step"]==last["step"]+sum(z["labels"]>0 for z in r["history"])
        if r["eval"]:
            value=r["eval"]["scores"]["nll"]
            assert r["eval"]["scores"]["labels"]==dev["labels"]
            failed=failed+1 if value>best*.998 else 0
            best=min(best,value)
            checks.append([r["step"],value,failed])
        last=dict(window=r["window"],step=r["step"],record=w.digest(p),targets=r["targets"])
    return last,best,failed,checks


def bench(net,dev,home,meta):
    result,elapsed=evaluate(net,dev,home)
    assert result["labels"]==meta["backing"]["dev"]["labels"]and math.isfinite(result["nll"])
    return dict(scores=result,seconds=elapsed)


def begin(home,place,meta,net,part,opt,dev,seed,split):
    initial=net.initial(12)
    if split=="chat":
        d,n,_=previous(home,seed)
        earlier=w.read(d/"start.json")["meta"]
        assert earlier["programs"]==meta["programs"] and earlier["seed"]==seed
        resume(d,n,earlier,net,part,opt)
        # Every new stream begins with reset, including both rehearsal lanes.
    s=place/"start.json"
    if not s.exists():
        score=bench(net,dev,home,meta)
        note(s,dict(meta=meta,writer=w.flat(net),proof=proof(part,opt,initial),dev=score))
    doc=w.read(s)
    assert doc["meta"]==meta and doc["writer"]==w.flat(net)and doc["proof"]==proof(part,opt,initial)
    print("guided before",seed,split,doc["dev"]["scores"],flush=True)
    return initial


def run(private,home,seed,split,mode,blocks):
    assert mode in ("pre","block") and 1<=blocks<=1000
    directory=here(home,seed,split)
    directory.mkdir(exist_ok=True)
    temp=guard(home)
    net,part,fixed=base(home,seed)
    fast.enable()
    source,dev,ret,backing=material(private,home,seed,split)
    meta=specification(home,seed,split,fixed,backing)
    opt=torch.optim.Adam(part.parameters(),lr=STEP,foreach=False)
    carry=begin(home,directory,meta,net,part,opt,dev,seed,split)
    net.train()
    last,best,fail,checks=timeline(directory,meta)
    n,j=last["window"],last["step"]
    end=source.windows
    if n:carry=resume(directory,n,meta,net,part,opt)
    assert n<=end and sum(x.numel()for g in carry for x in g)==12*meta["values"]
    p=directory/"pre.json"
    if mode=="pre" and p.exists():
        assert w.read(p)["config"]==w.stamp(meta) and n>0
        return
    test=None
    if mode=="block":
        test=w.read(p)
        assert test["config"]==w.stamp(meta) and j>=100
        assert w.digest(directory/("record%d.json"%test["from_window"]))==test["prior"]
        assert j==100 or (directory/"replayed.json").exists()
    assert mode=="block"or j<=100
    if fail>=3 and n<end:
        print("plateau",seed,split,checks[-3:],flush=True)
        return
    torch.cuda.reset_peak_memory_stats()
    heat=[temp]
    log=[]
    verify=[]
    allotted=blocks
    since=time.monotonic()
    while n<end and allotted>0:
        heat.append(guard(home))
        count=min(25, end-n)
        x,y,sizes=chunks(source,ret,n,j,count)
        for l in range(count):
            row,carry=tick(net,part,opt,carry,x[l],y[l],n+1,j,end,sizes[l])
            j=row["step"]
            n+=1
            log.append(row)
            if 100<j<=110:verify.append(row)
            if j==110 and row["labels"]:
                replay=dict(config=w.stamp(meta),prior=last["record"],from_window=last["window"],
                            last=n,steps=verify)
                assert sum(q["labels"]>0 for q in verify)==10
                if mode=="pre":
                    note(p,replay)
                    print("continuous through 110",seed,split,n,flush=True)
                    return
                assert replay==test
                proof_path=directory/"replayed.json"
                if not proof_path.exists():note(proof_path,replay)
                assert w.read(proof_path)==test
                print("identical 101-110",seed,split,n,flush=True)
            if n%100==0 or n==1:
                print("BLUELEAF",seed,split,n,j,round(row.get("loss",0),4),heat[-1],
                      round(time.monotonic()-since,2),flush=True)
            if n==end or row["labels"] and (j==100 or j%BLOCK==0):
                finished=time.monotonic()-since
                mark=None
                attended=sum(source.summary(n*SPAN))
                if j!=100:
                    mark=bench(net,dev,home,meta)
                    current=mark["scores"]["nll"]
                    fail=fail+1 if current>best*.998 else 0
                    best=min(best,current)
                    checks.append([j,current,fail])
                    allotted-=1
                    print("guided",seed,split,n,j,current,attended,fail,flush=True)
                last=record(directory,meta,net,part,opt,carry,n,j,last,log,finished,
                            heat+[guard(home)],mark,attended)
                assert checks==timeline(directory,meta)[3]
                if fail>=3 and n<end:
                    print("plateau",seed,split,checks[-3:],flush=True)
                    return
                log=[]
                heat=[heat[-1]]
                since=time.monotonic()
                if allotted==0:break
    if n==end:
        stats=backing["plan"]["summary"]
        assert last["targets"]==meta["targets"] and sum(source.summary(n*SPAN))==stats["visits"]
        final=dict(seed=seed,window=n,windows=end,step=j,final=last["record"],
                   history=checks,status="complete",targets=last["targets"],used=stats["visits"])
        f=directory/"done.json"
        if not f.exists():note(f,final)
        assert w.read(f)==final and j>=110


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize and len(sys.argv)in (6,7)
    run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),sys.argv[4],sys.argv[5],
        int(sys.argv[6]) if len(sys.argv)==7 else 1)
