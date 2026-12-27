"""PLAYHOUSE. Six whole turns, frozen reader, bounded corrective return during teacher forcing."""
from pathlib import Path
import hashlib,itertools,math,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bookcloth_cell as subject
import treadle_cell as recent
import playhouse_cases as q
from playhouse_cases import c,N,SLOTS
from bobbin_teach import torch,nn,F,u,ctl
PINS=(
    ("7d8ddafffb78c87e5d1a242200fc6bcf9617f7830e3f6427f94470bc125318ca",
     "16a83511aaa56cf8fb42603a40122cd1cd7aa923b13d22757b674f7ea4f2b8ee",
     "b3e270631d008bc1ef3c0641ed01235f29326ca5bed03f389d0b14c602ac2cd9",
     "2d135559066fe482252916259e6392c0ccb8fdbe510294b092457c28267c050e"),
    ("1d8f9c6af423dc44446de85ba0585fcfed9b6a1a77558c4fc004ef68ef9d4151",
     "76cdc57921a125c28150a2d19c7d6118d1fd29be4b6ffc6aeadcf96f7b534884",
     "3311ce8e0cfc08def86fb398ea47f1600f7d98bf0e7300e8254f0a9ee0c9c6ff",
     "9d58c9606296c491aaf17c7c08f141bcdc6b3ab5ffd313b9b080dd8dc6cc2df5"),
    ("50c6f9f7bd71d6f30335e62a5a007c6cdab04673726d539ba6bff72235749cc5",
     "43f4b578a9a5105fd9f13c5a7d3260822bdfe2c58e88b9c8b6019c4098bb856f",
     "ef984218b7abfcf86cc581da554f43381993e916c5c98443ad5d3686c1c72f2e",
     "f42222599ee5636a8d3dbc0746d253bb897ed97a359e491ab77d3d57cffbdae4"),
)
RATE=(.0001,.0003,.0003)
LOSS=(1.,.35,.7)
PASSES=6


def packet(i,j,lex,s,device,arm):
    batch,rows,size=q.training(i,j,lex,arm)
    assert len(rows)==len(batch)==N and all(1<=len(v)<=SLOTS for v in batch)
    def grid(j,pad):
        return torch.tensor([x[j]+[pad]*(size-len(x[j]))for x in rows],device=device,dtype=torch.long)
    x,y,g,links=(grid(k,pad)for k,pad in enumerate((0,-100,-100,0)))
    owners=list(itertools.chain.from_iterable([list(row)+[None]*(SLOTS-len(row))for row in batch]))
    seen=s.lines([req[0]if req else "Blank."for req in owners])
    info=tuple(z.to(device)for z in seen)
    a,b=torch.where(y!=-100)
    t=links[a,b]
    assert (t<SLOTS).all()
    marker=[c.pin(batch)]+[c.pin(v)for v in rows]
    return x,(a,b,t,y[a,b],g[a,b]),info,marker


def check_manifest(rows,i,arm):
    course=hashlib.sha256()
    codes=hashlib.sha256()
    for record in rows:
        tag=record["samples"]
        assert len(tag)==N+1
        course.update(tag[0].encode("ascii"))
        for tok in tag[1:]:codes.update(tok.encode("ascii"))
    k=2*q.ARMS.index(arm)
    assert (course.hexdigest(),codes.hexdigest())==PINS[i-1][k:k+2]


@torch.no_grad()
def listen(net,info):
    """Identical contact function to the free author. No role or label input."""
    bank=net.floor.initial(N)
    old=subject.empty(bank)
    history=[]
    for k in range(SLOTS):
        seen=tuple(t[k::SLOTS]for t in info)
        bank,(sig,mode),_,old,prior,_,_=subject.contact(net.floor,net.threader,bank,seen,old,"both")
        history.append((sig,mode,prior))
    return tuple(torch.stack(group,1)for group in zip(*history,strict=True))


def parallel(correction,x,prior,opening,rounds=PASSES):
    """Each pass replaces one more step of the previous trace with its own prediction.
    The preceding row in the flattened batch is ignored at every reply onset.
    Each correction is a function of past predictions only.
    """
    assert prior.shape==(len(x),17)and opening.shape==(len(x),)and rounds>=1
    trace=x.new_zeros(len(x),15)
    for j in range(rounds):
        older=F.pad(trace[:-1],(0,0,1,0))
        votes=correction(x,older*(~opening[:,None]))[0]+prior*opening[:,None]
        trace=votes.softmax(1)[:,2:]
    return votes


@torch.no_grad()
def serial(correction,x,prior,opening):
    """Reference recurrence with the same arithmetic as the deployed writer."""
    active=torch.where(opening)[0].tolist()
    assert active[0]==0
    edge=[b-a for a,b in zip(active,active[1:]+[len(x)],strict=True)]
    left=torch.tensor(active,device=x.device)
    steps=torch.tensor(edge,device=x.device)
    trace=x.new_zeros(len(left),15)
    ans=torch.empty_like(prior)
    for t in range(max(edge)):
        index=(left+t).clamp_max(len(x)-1)
        scores,trace,_=correction(x[index],trace)
        if t==0:
            scores=scores+prior[index]
            trace=scores.softmax(1)[:,2:]
        alive=steps>t
        ans[index[alive]]=scores[alive]
    return ans


def answer(net,last,v,prior,signals,mode):
    return recent.features(net.relay,v,last,signals,mode),prior,last.eq(2)


def apply_current(net,x,info):
    sig,m,prior=listen(net,info)
    drive=net.inlet(sig.flatten(0,1),info,"focus").reshape(N,SLOTS,640)
    electrical,enabled,begin=u.emit(x,drive)
    return sig,m,prior,electrical,enabled,begin


def step(net,part,opt,packet,j,identity=False):
    x,(row,t,request,y,g),info,marker=packet
    for group,best in zip(opt.param_groups,RATE,strict=True):
        group["lr"]=best*min(1.,j/24.)*(.55+.45*math.cos(math.pi*(j-1)/ctl.STEPS))
    opt.zero_grad(set_to_none=True)
    sig,m,prior,electrical,enabled,begin=apply_current(net,x,info)
    assert enabled.sum()==len(t)and enabled[row,t].all()and torch.equal(begin[row,t]-1,request)
    with torch.autocast("cuda",dtype=torch.bfloat16):
        original,_,v=u.voltage(net.writer,x,electrical)
    raw=original[row,t].float()
    signals=sig[row,request]
    last=x[row,t]
    features=answer(net,last,v[row,t],prior[row,request],signals,m[row,request])
    choice=parallel(net.treadle,*features)
    scores=recent.project(net.relay,choice,raw,signals)
    parts=[g==0,g==1,g>=2]
    obj=F.cross_entropy(scores,y,reduction="none")
    teach=F.cross_entropy(choice,g,reduction="none")
    main=sum(obj[p].mean()for p in parts)/3
    branch=sum(teach[p].mean()for p in parts)/3
    items=(main,F.cross_entropy(raw,y),branch)
    loss=sum(value*weight for value,weight in zip(items,LOSS,strict=True))
    assert torch.isfinite(loss)and torch.isfinite(scores).all()
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(part.parameters(),1.,error_if_nonfinite=True,foreach=False)
    if identity:
        assert all(p.grad is None for p in net.parameters()if not p.requires_grad)
        assert all(sum(float(p.grad.abs().sum())for p in block.parameters()if p.grad is not None)>0
                   for block in (part.writer.goal,part.writer.trace,part.writer.tail,part.relay,part.inlet))
    evidence={}
    if j in (1,100,110,320,640):
        with torch.no_grad():
            strict=serial(net.treadle,*features)
            exact=recent.project(net.relay,strict,raw,signals)
            evidence=dict(delta=float((choice-strict).abs().max()),
                          different=int((scores.argmax(1)!=exact.argmax(1)).sum()),
                          source_delta=int((choice.argmax(1)!=strict.argmax(1)).sum()))
    opt.step()
    matches=scores.argmax(1)==y
    return dict(j=j,samples=marker,ticks=x.numel(),live=int((x!=0).sum())+N,
           pieces=len(y),marked=int(parts[-1].sum()),cost=float(loss.detach()),grad=float(norm),**evidence,
           terms=[float(a.detach())for a in items],prompt=int(matches.sum()),
           precise=int(matches[parts[-1]].sum()),source=int((choice.argmax(1)==g).sum()))
