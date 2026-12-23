"""CUEBOOKR. Fixed teacher-forced prefix extraction and training.

Only first replies. The model and deployed tick never see the target mask.
All samples, including the last partial batch, count once per epoch.
"""
from pathlib import Path
import sys
from time import monotonic
import math
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import cuebookr_cell as cell
import cuebook_gate as prior
import seafold_wire as w

LR=.008
BATCH=256
EPOCHS=12
RNG=16745323
SPAN=72
ROWS=SPAN*16
ARMS=("base","linked","permuted","exchange")


def support(target,keep):
    assert keep.shape==(SPAN,16,224) and tuple(target.shape[1:])==(16,224)
    columns=target[:SPAN].cpu()[keep].unique(sorted=True)
    assert columns.dtype==torch.int64 and 16<len(columns)<2048
    assert columns[0]==3 and columns[1]>=8 and columns[-1]<4096
    return columns


def current(seed,ids):
    torch.manual_seed(RNG+seed)
    return cell.Current(ids)


def pack(practice,readout,raw,first,tail,features,choices,other):
    base,gates,pending=readout.currents(raw,features,choices,first,tail)
    view=practice.sensory(raw,first)
    a=base.index_select(-1,practice.columns)
    b=base.index_select(-1,other).logsumexp(-1,keepdim=True)
    return view,torch.cat((a,b),-1),pending,base


@torch.no_grad()
def extract(i,net,reader,a,text,target,probe=False,wait=lambda:None):
    keep=torch.from_numpy(a["labels"]).ge(0)
    columns=support(target,keep)
    excluded=torch.ones(4096,dtype=torch.bool)
    excluded[columns]=False
    other=excluded.nonzero().flatten()
    projector=current(i,columns)
    sense=torch.from_numpy(a["timing_x"]).float()
    decay=torch.from_numpy(a["timing_r"]).float()
    assert sense.size(0)==decay.size(0)==ROWS
    z=0
    total=int(keep.sum())
    x=torch.empty(total,len(columns)+1,dtype=torch.float32)
    g=torch.empty_like(x)
    y=torch.empty(total,dtype=torch.long)
    group=torch.empty_like(y)
    evidence=torch.empty(ROWS,cell.EVIDENCE)
    largest=0.
    checked=0
    reset=(0,1)
    for k in range(2 if probe else SPAN):
        if k%8==0:wait()
        view=text[k]
        mask=keep[k]
        where=mask.long().argmax(-1)
        n=mask.sum(-1)
        step=torch.arange(224)[None]-where[:,None]
        assert torch.equal(mask,(step>=0)&(step<n[:,None]))and n.min()>0
        prefix=view.cpu()
        truth=target[k].cpu()
        assert (prefix[:,:2]==torch.tensor(reset)).all()
        assert torch.equal(prefix[mask],torch.where(step[mask]==0,2,
                  torch.roll(truth,1,1)[mask]))
        assert (truth[torch.arange(16),where+n-1]==3).all()
        raw,_=net(view)
        raw=raw.float().cpu()
        assert raw.shape==(16,224,4096) and torch.isfinite(raw).all()
        offset=16*k
        scope=slice(offset,offset+16)
        feat,values=reader.gather(sense[scope],decay[scope])
        assert torch.equal(feat,torch.cat((sense[scope].amax(1),decay[scope]),-1))
        evidence[scope]=values[:,1:].flatten(1)
        pending=reader.initial(16)
        harness=cell.Joined(reader,projector)
        for t in range(int(n.max())):
            items=torch.nonzero(n>t).flatten()
            slot=where[items]+t
            before=raw[items,slot]
            first=torch.full((len(items),),t==0,dtype=torch.bool)
            live=pending[items]
            weight=values[items]
            sensory=feat[items]
            u,v,acts,base=pack(projector,reader,before,first,live,sensory,weight,other)
            labels=truth[items,slot]
            ids=torch.searchsorted(columns,labels.contiguous())
            assert torch.equal(columns[ids],labels)
            if k<2 or t==0:
                joined,_,tails=harness.currents(before,sensory,weight,first,live)
                assert torch.equal(joined,base)and torch.equal(tails,acts)
                assert torch.equal(u,projector.sensory(before,first))
                loss=F.cross_entropy(base,labels,reduction="none")
                alternate=F.cross_entropy(v,ids,reduction="none")
                gap=float((loss-alternate).abs().max())
                assert gap<=.00002
                largest=max(largest,gap)
                checked+=len(items)
            to=z+len(items)
            x[z:to]=u
            g[z:to]=v
            y[z:to]=ids
            group[z:to]=items+offset
            z=to
            # The label only enters the next position as an issued prefix.
            pending[items]=reader.commit(labels,acts)
        if k in (0,17,35,71):print("extract",k+1,z,len(columns),flush=True)
    assert z==int(keep[:2 if probe else SPAN].sum())
    assert torch.equal(group[:z].bincount(),keep[:2 if probe else SPAN].sum(-1).flatten())
    used=(2 if probe else SPAN)*16
    dataset=tuple(t[:z]for t in (x,g,y,group))+(evidence[:used],)
    audit=dict(values=[prior.key(t)for t in dataset],episodes=used,positions=z,paired=checked,error=largest)
    return columns,dataset,audit


def fit(seed,columns,storage,permute,smoke=False,wait=lambda:None):
    x,base,y,rows,views=storage
    model=current(seed,columns)
    coefficients=model.count
    expected=w.flat(model)
    opt=torch.optim.Adam(model.parameters(),lr=LR,weight_decay=0.,foreach=False,fused=False)
    draws=torch.Generator().manual_seed(RNG+500+seed)
    routing=torch.Generator().manual_seed(RNG+900+seed)
    log=[]
    stats=[]
    t0=monotonic()
    for epoch in range(1 if smoke else EPOCHS):
        wait()
        order=torch.randperm(len(y),generator=draws)
        perm=torch.randperm(len(views),generator=routing)
        assignment=perm if permute else torch.arange(len(views))
        stats.append([prior.key(order),prior.key(assignment),int(assignment.eq(torch.arange(len(views))).sum())])
        for indices in order.split(BATCH):
            opt.zero_grad(set_to_none=True)
            raw=model(x[indices],views[assignment[rows[indices]]])
            combined=base[indices]+F.pad(raw,(0,1))
            assert torch.isfinite(combined).all()
            err=F.cross_entropy(combined,y[indices])
            err.backward()
            da,db,dw=[float(t.weight.grad.norm())for t in (model.activity,model.evidence,model.terminal)]
            if len(log)==0:assert da==db==0. and dw>0 and not raw.detach().any()
            if len(log)==1:assert min(da,db,dw)>0.
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            log.append([len(indices),float(err.detach()),float(norm),da,db,dw])
            if smoke and len(log)==3:break
        if epoch in (0,5,11):print("shuffle",int(permute),epoch+1,len(log),round(log[-1][1],4),flush=True)
    assert len(log)==(3 if smoke else EPOCHS*math.ceil(len(y)/BATCH))
    assert w.flat(model)!=expected
    return model,dict(first=expected,size=coefficients,last=w.flat(model),
                 steps=log,plans=stats,seconds=monotonic()-t0)


def train(folder,i,net,reader,a,text,target,origin,smoke=False,wait=lambda:None):
    before=monotonic()
    assert not torch.is_grad_enabled()or not any(p.requires_grad for p in net.parameters())
    author=w.flat(net)
    word=w.flat(reader)
    cols,storage,record=extract(i,net,reader,a,text,target,smoke,wait)
    sig=dict(seed=i,author=author,reader=word,prior=origin,active=cols.tolist(),
          parameters=cell.RANK*(len(cols)*2+2+cell.EVIDENCE),gain=cell.LIMIT,
          rank=cell.RANK,span=SPAN,epochs=EPOCHS,rate=LR,batch=BATCH,rng=RNG,
          arms=list(ARMS),framework=str(torch.__version__),loss="next")
    start=monotonic()
    trained={}
    weights={}
    with torch.enable_grad():
        for mode in ARMS[1:3]:
            model,track=fit(i,cols,storage,mode=="permuted",smoke,wait)
            assert model.count==sig["parameters"]
            trained[mode]=track
            weights[mode]=model
    assert trained["linked"]["first"]==trained["permuted"]["first"]
    assert [q[0] for q in trained["linked"]["plans"]]==[q[0] for q in trained["permuted"]["plans"]]
    assert trained["linked"]["last"]!=trained["permuted"]["last"]
    assert w.flat(net)==author and w.flat(reader)==word
    if smoke:
        print("smoke",len(cols),record["paired"],record["error"],sig["parameters"])
        return
    wait()
    folder.mkdir(exist_ok=False)
    source=w.write(folder/"settings.json",sig)
    for mode,choice in weights.items():assert w.dump_flat(folder/(mode+".f32"),choice)==trained[mode]["last"]
    w.write(folder/"training.json",dict(settings=source,audit=record,records=trained,
              extract=start-before,wall=monotonic()-before))
