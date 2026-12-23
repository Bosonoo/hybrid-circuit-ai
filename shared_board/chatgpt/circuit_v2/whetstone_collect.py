"""WHETSTONE. Revisit only practice in the frozen 52M forecast circuit."""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import sys
from pathlib import Path
from shutil import disk_usage
from time import monotonic,sleep
import random
import numpy as np
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import whetstone_cell as cell
import foreshadow_restore as package
from foreshadow_restore import train,examiner,w

N=128
WIDTH=4096
SEED=17106749


def location(h,i,dev):
    assert dev in ("cpu","cuda") and i in (1,2,3)
    return h/("v2whetstone"+dev+str(i))


def files():
    return {key:w.digest(Path(__file__).resolve().with_name(key+".py"))for key in
           ("whetstone_cell","whetstone_collect","foreshadow_cell","foreshadow_train","foreshadow_read",
            "foreshadow_restore","seafold_read","seafold_wire","book_scan")}


def free(h):
    t=monotonic()
    while disk_usage(h).free<17*2**30:
        if monotonic()-t>=900:raise RuntimeError("disk reserve")
        sleep(10)


def check(h):
    assert sys.flags.isolated and not sys.flags.optimize
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    free(h)
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)


def choices():
    r=random.Random(SEED)
    picks=[]
    for j in range(16):
        picks.extend([64*j+8*k+idx for k,idx in enumerate(r.sample(range(8),8))])
    assert len(picks)==N and len(set(picks))==N and min(picks)>=0 and max(picks)<1024
    return picks


def author(h,i,dev):
    p,l,_,d=package.paths(h,i)
    info,brief=train.source(p,l,dev)
    original=examiner.policy(p,d,info,dev,"forecast")
    path=d/"author_forecast"
    a=w.read(path/"loaded.json")
    assert w.flat(original)==a["identity"] and a["checked"]==w.digest(path/"exam.json")
    assert w.read(path/"exam.json")["proof"]==w.read(path/"replay.json")["proof"]
    return original,p,l,dict(seed=i,device=dev,author=a["identity"],receipt=w.digest(path/"loaded.json"),
            study=w.digest(l/"deck.json"),data=brief["payload"]["dialogue.i16"],code=files(),
            torch=str(torch.__version__),picks=choices(),general=SEED,init=cell.SEED+i)


def course(l,cfg):
    assert w.digest(l/"dialogue.i16")==cfg["data"]
    raw=np.fromfile(l/"dialogue.i16",dtype="<i2")
    x=torch.from_numpy(raw.reshape(1024,16,320)[cfg["picks"]]).long()
    assert x.min()==0 and x.max()<WIDTH and (x[:,:,0]==0).all()and(x[:,:,1]==1).all()
    marker=2*x.eq(2).int().cumsum(2)-x.eq(3).int().cumsum(2)
    assert marker.abs().max()<=1 and not marker[:,:,-1].any()
    y=x.roll(-1,2).masked_fill(marker.ne(1),-100)
    assert torch.all(y.eq(3)|y.ge(8)|y.eq(-100))
    columns=y[y.ne(-100)].unique(sorted=True)
    assert y.eq(3).sum()==x.eq(2).sum() and columns[0]==3
    return x,y,columns


def encoding(logits,item,words,preliminary,link):
    # Select only predictions of response pieces from each original visit.
    # "words" holds the observed input, never the next piece.
    eligible=item.ne(-100)
    raw=logits[eligible].float()
    start=words.eq(2)
    at=torch.arange(words.size(1),device=words.device)
    i=(start.long()*at[None]).cummax(dim=1).values
    assert (i[eligible]>0).all()
    hold=preliminary.gather(1,i[...,None].expand(-1,-1,cell.D))[eligible]
    now=preliminary[eligible]
    first=start[eligible]
    assert torch.equal(hold[first],now[first])
    assert raw.isfinite().all()and hold.abs().max()<=1.0001 and now.abs().max()<=1.0001
    signal=link.feature(raw,first)
    dest=torch.searchsorted(link.cols,item[eligible])
    assert torch.equal(link.cols[dest],item[eligible])
    full=raw.index_select(1,link.cols)
    outside=raw.index_fill(1,link.cols,-torch.inf).logsumexp(-1,keepdim=True)
    assert outside.isfinite().all()
    # Test the reduced loss with a nonzero, position-dependent intervention.
    m=min(24,len(signal))
    delta=signal[:m,:-1].sin()*3.
    revised=raw[:m]+torch.zeros_like(raw[:m]).index_copy_(-1,link.cols,delta)
    ref=F.cross_entropy(revised,item[eligible][:m],reduction="none")
    short=F.cross_entropy(torch.cat((full[:m]+delta,outside[:m]),1),dest[:m],reduction="none")
    err=float((ref-short).abs().max())
    assert err<2e-5
    return dict(raw=full,base=outside,sense=signal,live=now,hold=hold,y=dest),err


def verify(net,arm,x):
    # Run an identical prefix with a changed future and compare serial output
    # and first-proposal holding in the exact deployment transition.
    probe=x[:2,:96].contiguous()
    cut=40
    altered=probe.clone()
    altered[:,cut:]=8
    q,_,p=net.stage(probe,net.initial(2))
    r,_,z=net.stage(altered,net.initial(2))
    assert torch.equal(q[:,:cut],r[:,:cut]) and torch.equal(p[:,:cut],z[:,:cut])
    live=cell.Writer(net,"hold",arm)
    state=live.initial(2)
    output=[]
    present=[]
    held=[]
    for j in range(probe.size(1)):
        y,state=live(probe[:,j:j+1],state)
        output.append(y)
        held.append(live.evidence(state))
        present.append(state[-1][-1])
    orig=torch.cat(output,1)
    head=torch.stack(present,1)
    echo=torch.stack(held,1)
    test=torch.arange(probe.size(1),device=probe.device)
    idx=(probe.eq(2).long()*test[None]).cummax(dim=1).values
    # Entry zero clears both paths, including right-padding after short replies.
    reset=(probe.eq(0).long()*test[None]).cummax(dim=1).values
    should=head.gather(1,idx[...,None].expand(-1,-1,cell.D)).masked_fill(idx.le(reset)[...,None],0.)
    assert torch.equal(should,echo) and probe.eq(2).any()
    scale=float((orig-q).abs().max())
    drift=float((head-p).abs().max())
    assert drift<=.001 and scale<=.003
    pre=arm.apply_to(q,probe.eq(2),p)
    assert torch.equal(q,pre)
    return dict(tested=probe.numel(),changes=0,serial=scale,activity=drift,markers=int(probe.eq(2).sum()),
                flips=int((orig.argmax(-1)!=q.argmax(-1)).sum()),initial=w.flat(arm))


def save_atom(p,table):
    fields={k:z.cpu().numpy()for k,z in table.items()}
    if not p.exists():
        with p.open("xb")as stream:np.savez(stream,**fields)
    with np.load(p,allow_pickle=False)as rec:
        assert set(fields)==set(rec.files) and all(np.array_equal(v,rec[k])for k,v in fields.items())
    return w.digest(p)


@torch.no_grad()
def run(h,i,dev,how):
    assert how in ("smoke","collect")
    t0=monotonic()
    check(h)
    model,p,l,info=author(h,i,dev)
    x,y,cols=course(l,info)
    net=cell.make(i,cols,dev)
    folder=location(h,i,dev)
    folder.mkdir(exist_ok=True)
    audit=verify(model,net,x[0].to(dev))
    print("parity",i,dev,audit,flush=True)
    index={}
    count=turns=0
    worst=0.
    start=monotonic()
    for j in range(2 if how=="smoke"else N):
        free(h)
        inputs=x[j].to(dev)
        labels=y[j].to(dev)
        v,_,state=model.stage(inputs,model.initial(len(inputs)))
        table,error=encoding(v,labels,inputs,state,net)
        worst=max(worst,error)
        name="batch%03d"%j
        index[name]=save_atom(folder/(name+".npz"),table)
        count+=len(table["y"])
        turns+=int(inputs.eq(2).sum())
        if j%8==0:print(how,i,dev,j,count,round(monotonic()-start,2),flush=True)
    assert w.flat(model)==info["author"]
    if how=="collect":
        assert count==y.ne(-100).sum()and turns==y.eq(3).sum()
    proof=dict(config=info,columns=cols.tolist(),count=count,turns=turns,params=net.params,
               audit=audit,files=index,worst=worst)
    target=folder/(how+".json")
    if target.exists():assert w.read(target)["proof"]==proof
    else:w.write(target,dict(proof=proof,seconds=monotonic()-start,setup=start-t0,
                      peak=torch.cuda.max_memory_allocated()if dev=="cuda"else 0))
    print(how,i,dev,count,turns,len(cols),worst,flush=True)


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),*sys.argv[3:])
