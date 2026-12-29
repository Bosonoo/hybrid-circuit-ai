"""LECTERN. Training-only feedback on attention to competing quoted commands."""
from pathlib import Path
import sys,time,re
from functools import lru_cache
sys.path.insert(0,str(Path(__file__).resolve().parent))
import vocative_material as source
import vocative_fit as base
from vocative_cell import (guard,read,save,torch,sha,setup,pin,observed,fingerprint,
                           STATES,EXTRA,F)
import seesaw_cell as cell
import seesaw_fit as earlier
import helmsman_cases as teachers
from helmsman_fit import stream,snapshot,checkpoint

STEPS=STATES[-1]
TAPS=("middle",)
ARMS=("middlefree","middleboth","middlelive","middlereverse")
ALL=(*TAPS,*ARMS)


def folder(h,i):
    assert h.is_dir()and h.resolve()==h and i in (1,2,3)
    d=h/"v2lectern29"/str(i)
    assert d.resolve()==d and not any((p/".git").exists()for p in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def tap(s):
    assert s in ALL
    head,=[k for k in TAPS if s.startswith(k)]
    return head


def code():return dict(earlier=pin(earlier.code()),source=pin(source.code()),base=pin(base.code()),cell=sha(Path(cell.__file__)),fit=sha(Path(__file__)))


def config(i,arm,record):
    cfg=record["cfg"]
    return dict(seed=i,arm=arm,code=code(),n=7047,start=cfg["check"]["origin"],steps=STEPS,
                data=pin(record),order=pin(stream(i)*4),lr=.004,held=EXTRA,engine=str(torch.__version__))


@lru_cache(maxsize=768)
def examples(i,k,w):
    """These teaching masks must never enter a circuit forward call."""
    batch=teachers.messages(teachers.extra(i,k),k,True,w)
    assert len(batch)==32
    nr=[]
    slots=[]
    keep=[]
    for j,(text,y)in enumerate(batch):
        words=list(teachers.WORD.finditer(text))
        nr.append(len(words))
        if j%4<2:continue
        q=re.findall(r'"([^"]+)\."',text)
        assert len(q)==2 and y==j%4-2
        active=1-(w+k+j//4)%2
        positions=(active,1-active)
        spans=[]
        for p in positions:
            a=text.index('"'+q[p]+'."')+1
            b=a+len(q[p])
            indices=tuple(n for n,r in enumerate(words)if a<=r.start()and r.end()<=b)
            assert " ".join(words[n].group()for n in indices)==q[p]
            spans.append(indices)
        assert not set(spans[0])&set(spans[1])
        assert (q[positions[y]],q[positions[1-y]])in teachers.PAIRS
        slots.append(j)
        keep.append(spans)
    which=torch.tensor(slots)
    mask=torch.zeros(16,2,max(nr),dtype=torch.bool)
    for j,spans in enumerate(keep):
        for a,g in enumerate(spans):mask[j,a,list(g)]=True
    assert mask.any(2).all()and mask.sum(1).max()==1
    return torch.tensor(nr),torch.tensor([q[1]for q in batch]),which,mask


def supervise(arm,rank,valid,y,tag):
    lengths,classes,index,mask=tag
    assert rank.shape==valid.shape and torch.equal(valid.sum(1),lengths)
    assert torch.equal(classes,y)
    assert len(index)==16 and mask.shape==(16,2,rank.size(1))
    assert (mask&~valid[index,None,:]).count_nonzero()==0
    score=rank[index].log_softmax(-1)
    mass=torch.logsumexp(score[:,None,:].masked_fill(~mask,-torch.inf),2)
    assert torch.isfinite(mass).all()
    if arm=="middlelive":return -mass[:,0].mean()
    if arm=="middlereverse":return -mass[:,1].mean()
    assert arm=="middleboth"
    return -mass.mean()


def place(h,i,arm):
    p=folder(h,i)/arm
    assert arm in ARMS and p.resolve()==p
    p.mkdir(exist_ok=True)
    return p


def budget(h,i,t):
    d=folder(h,i)
    guard(d,t)
    assert sum(p.stat().st_size for p in d.rglob("*")if p.is_file())<2**30-2**23


def fit(h,i,arm,mode,material,record):
    t=time.monotonic()
    budget(h,i,t)
    assert mode in ("pre","fit")
    pre=mode=="pre"
    d=place(h,i,arm)
    cfg=config(i,arm,record)
    dest=d/(mode+".json")
    if dest.exists():
        row=read(dest)
        assert cfg==row["cfg"]
        checkpoint(d,100 if pre else STEPS,cfg,row["mark"])
        return
    m=cell.create(i,"middlecov").train()
    assert cfg["start"]==fingerprint(m.state_dict())
    opt=torch.optim.Adam(m.parameters(),lr=cfg["lr"],foreach=False)
    log=[]
    if not pre:
        early=read(d/"pre.json")
        assert early["cfg"]==cfg and len(early["rows"])==110
        q=checkpoint(d,100,cfg,early["mark"])
        m.load_state_dict(q["net"],strict=True)
        opt.load_state_dict(q["opt"])
        log=early["rows"][:100]
        assert q["log"]==pin(log)and fingerprint(opt.state_dict())==log[-1]["optimizer"]
    order=stream(i)*4
    assert len(order)==STEPS and cfg["order"]==pin(order)
    for j in range(len(log)+1,111 if pre else STEPS+1):
        k=order[j-1]
        flip=((j-1)//128)%2
        batch,y=material[2*k+flip]
        assert len(y)==32 and y.bincount().tolist()==[16,16]
        opt.zero_grad(set_to_none=True)
        logits,rank,_=m(observed(batch,tap(arm)))
        loss=F.nll_loss(logits,y)
        if arm!="middlefree":
            teacher=examples(i,k,flip)
            loss=loss+.25*supervise(arm,rank,batch[2],y,teacher)
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(m.parameters(),1.,foreach=False,error_if_nonfinite=True)
        opt.step()
        hit=logits.detach().argmax(1)==y
        row=dict(step=j,batch=k,mirror=flip,words=int(batch[2].sum()),loss=round(float(loss.detach())*1.e6),
                 norm=round(float(norm)*1.e6),correct=int(hit.sum()),groups=int(hit.view(8,4).all(1).sum()))
        if 100<=j<=110 or j%128==0:
            row.update(model=fingerprint(m.state_dict()),optimizer=fingerprint(opt.state_dict()))
            budget(h,i,t)
        if not pre and j<=110:assert row==early["rows"][j-1]
        log.append(row)
        if j in (100,*STATES):
            mark=snapshot(d,j,dict(step=j,cfg=cfg,net=m.state_dict(),opt=opt.state_dict(),log=pin(log)))
            if j==STATES[0]:mid=mark
        if j%1024==0:
            print("LECTERN fit",i,arm,j,sum(z["groups"]for z in log[-128:]),round(time.monotonic()-t,1),flush=True)
    budget(h,i,t)
    save(dest,dict(cfg=cfg,rows=log,mark=mark,seconds=time.monotonic()-t,middle=None if pre else mid,
                   replay=0 if pre else 10))


def load(h,i,arm,record):
    if arm in TAPS:return base.load(h,i,arm,record)
    d=place(h,i,arm)
    x,y=[read(d/(p+".json"))for p in ("pre","fit")]
    cfg=config(i,arm,record)
    assert cfg==x["cfg"]==y["cfg"]and y["replay"]==10 and x["rows"]==y["rows"][:110]
    assert len(x["rows"])==110 and len(y["rows"])==STEPS
    models={}
    for j,mark in zip((100,*STATES),(x["mark"],y["middle"],y["mark"]),strict=True):
        q=checkpoint(d,j,cfg,mark)
        assert q["log"]==pin(y["rows"][:j])
        assert fingerprint(q["net"])==y["rows"][j-1]["model"]
        assert fingerprint(q["opt"])==y["rows"][j-1]["optimizer"]
        m=cell.create(i,"middlecov")
        m.load_state_dict(q["net"],strict=True)
        assert fingerprint(m.state_dict())==y["rows"][j-1]["model"]
        if j in STATES:models[j]=m.eval().requires_grad_(False)
    return models,y


def phase(h,i,mode):
    material,record=source.readout(h,i)
    seals=[fingerprint(x)for x in material]
    for arm in ARMS:
        fit(h,i,arm,mode,material,record)
        assert seals==[fingerprint(x)for x in material]
    if mode=="fit":
        records=[load(h,i,a,record)[1]["rows"]for a in ARMS]
        assert records[0]==earlier.load(h,i,"middlecov",record)[1]["rows"]
        for k in ("batch","mirror","words"):
            assert len({pin([v[k]for v in trace])for trace in records})==1
        print("LECTERN replay and exposure",i,10,len(records[0])*32,sum(r["words"]for r in records[0]))


if __name__=="__main__":
    setup()
    for k in sys.argv[3:]:phase(Path(sys.argv[1]),int(k),sys.argv[2])
