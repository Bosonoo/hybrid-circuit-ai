"""BATONR. Deterministic matched lesson order, original spelling surface, no held labels."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import threader2_fit as prev
import batonr_cases as c
import baton_cell as cell
from threader2_fit import guard,checkpoint,snapshot,fingerprint,sha,save,read,pin,torch,F,studio
from batonr_cases import ARMS,STEPS
DECK="d5f3ac25a81250a96f225c42d58e30c02a62bad5159d6ddb86a11f13f8d64f4a"
COURSE=(("ecc900bf2c66deccb31d21b2aecfbd1eed3c618c1bb3871d64092e2b6d4204e4","b09f7dff3304b91a3af7466f89ecac99da05ae2a2b7c11372b9c7257501dc765"),
        ("4d36aa885085285f841ea4bcb8fd5b2db0e418182921d4ca1cbf3f39c3558d82","b7ce7d515cbb7ed4ab5acc4ce01627b5c4213c27df83ae6d6f584f1c8e6dc668"),
        ("f07911670f449ea70b9b2893a7d052f0290797da8526229fb8af8e6adfbfb8f1","dec88baf56642427f102cd8a5db1101170c4cb106f1db88d7298730a457b1179"))
BUDGET=((463819,787200),(463733,789536),(462784,785600))


def scripts():
    return {**prev.code(),**{k:sha(Path(__file__).with_name(k+".py"))for k in
             ("batonr_fit","baton_cell","batonr_cases","baton_cases","promptbook_cases","threader2_fit")}}


def path(home,i,arm=None):
    assert i in (1,2,3)and arm in (None,*ARMS)
    d=home/"v2batonr28"/str(i)/(arm or "")
    assert d==d.resolve()and not any((a/".git").exists()for a in (d,*d.parents))
    return d


def resources(home,start):
    guard(home,start)
    assert sum(p.stat().st_size for p in (home/"v2batonr28").rglob("*")if p.is_file())<2**30


def build(i,arm):
    name,lesson=arm.split("_")
    seed=521041+5101*i
    torch.manual_seed(seed)
    m=cell.Focus(name)
    cfg=dict(seed=i,initial=seed,first=fingerprint(m.state_dict()),arm=arm,kind=name,course=lesson,
             writer=studio.evidence(i,"mixed")["model"],practice=COURSE[i-1][c.COURSES.index(lesson)],
             total=cell.PARAMETERS[name],live=BUDGET[i-1][0],padded=BUDGET[i-1][1],
             rate=.001,steps=STEPS,clip=1.,batch=c.BATCH,engine=str(torch.__version__).split("+")[0],
             deck=DECK,scripts=scripts())
    return m,cfg


def batch(surface,rows,width):
    x,_,valid=surface.lines([u for u,_,_ in rows],width)
    assert x.size(2)==39 and valid.all(0)[0] and len(rows)==32
    target=torch.zeros(len(rows),width+1)
    for j,(_,values,_)in enumerate(rows):
        target[j,list(values)]=1./len(values)
    assert not target[:,1:][~valid].any()and torch.allclose(target.sum(1),torch.ones(len(rows)))
    return x,valid,target


def update(model,opt,data):
    x,valid,labels=data
    opt.zero_grad(set_to_none=True)
    scores=model(x,valid)
    loss=-(F.log_softmax(scores,dim=-1)*labels).sum(1).mean()
    assert torch.isfinite(loss)
    hit=labels.gather(1,scores.argmax(1,True)).gt(0.).flatten()
    mass=(scores.softmax(1)*labels.gt(0.)).sum(1)
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True,foreach=False)
    opt.step()
    return dict(ok=int((hit&(mass>.5)).sum()),top=int(hit.sum()),n=int(valid.sum()),width=valid.numel(),
                loss=float(loss.detach()),grad=float(norm))


def train(home,i,arm,phase,packet):
    model,cfg=build(i,arm)
    opt=torch.optim.Adam(model.parameters(),lr=cfg["rate"],foreach=False)
    if phase=="check":
        record=update(model,opt,packet[0])
        assert record["grad"]>0 and fingerprint(model.state_dict())!=cfg["first"]
        update(model,opt,packet[1])
        assert all(x.grad is not None and x.grad.abs().sum()>0. for x in model.parameters())
        print("BATONR",i,arm,"tested",record["grad"],flush=True)
        return
    start=time.monotonic()
    d=path(home,i,arm)
    d.mkdir(parents=True,exist_ok=True)
    early=phase=="pre"
    f=d/(phase+".json")
    if f.exists():
        obj=read(f)
        assert obj["cfg"]==cfg
        checkpoint(d,100 if early else STEPS,cfg,obj["mark"])
        return
    trace=[]
    if not early:
        pre=read(d/"pre.json")
        assert cfg==pre["cfg"]and len(pre["rows"])==110
        saved=checkpoint(d,100,cfg,pre["mark"])
        model.load_state_dict(saved["net"],strict=True)
        opt.load_state_dict(saved["opt"])
        trace.extend(pre["rows"][:100])
        assert saved["log"]==pin(trace)
    for j in range(len(trace)+1,111 if early else STEPS+1):
        record=update(model,opt,packet[j-1])
        record.update(j=j)
        if j in (1,100,STEPS)or 101<=j<=110 or j%64==0:
            record.update(model=fingerprint(model.state_dict()),optimizer=fingerprint(opt.state_dict()))
            resources(home,start)
        if not early and 101<=j<=110:assert record==pre["rows"][j-1]
        trace.append(record)
        if j in (100,STEPS):
            mark=snapshot(d,j,dict(step=j,cfg=cfg,net=model.state_dict(),opt=opt.state_dict(),log=pin(trace)))
    resources(home,start)
    elapsed=time.monotonic()-start
    save(f,dict(cfg=cfg,mark=mark,rows=trace,replay=0 if early else 10,seconds=elapsed))
    print("BATONR",i,arm,len(trace),trace[-1]["ok"],round(elapsed,2),flush=True)


def load(home,i,arm,device="cpu"):
    d=path(home,i,arm)
    model,cfg=build(i,arm)
    early,end=[read(d/(key+".json"))for key in ("pre","fit")]
    assert early["cfg"]==end["cfg"]==cfg and end["replay"]==10
    assert len(end["rows"])==STEPS and len(early["rows"])==110 and early["rows"]==end["rows"][:110]
    for f,j in ((early,100),(end,STEPS)):
        z=checkpoint(d,j,cfg,f["mark"])
        assert z["log"]==pin(f["rows"][:j])and fingerprint(z["net"])==f["rows"][j-1]["model"]
    model.load_state_dict(z["net"],strict=True)
    return model.eval().requires_grad_(False).to(device),end


def phase(home,i,mode):
    start=time.monotonic()
    assert pin(c.deck())==DECK
    s=prev.get_surface(home,i)
    lesson=list(zip(*(c.block(i,j)for j in range(1,STEPS+1)),strict=True))
    assert tuple(pin(v)for v in lesson)==COURSE[i-1]
    widths=[max(len(c.word.findall(m))for group in pair for m,*_ in group)for pair in zip(*lesson,strict=True)]
    for label,course in zip(c.COURSES,lesson,strict=True):
        data=[batch(s,b,w)for b,w in zip(course,widths,strict=True)]
        assert (sum(int(u.sum())for x,u,t in data),sum(u.numel()for x,u,t in data))==BUDGET[i-1]
        for k in c.KINDS:train(home,i,k+"_"+label,mode,data)
        del data
        resources(home,start)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if sys.argv[2]=="check":
        c.audit()
        cell.check()
    assert sys.argv[2]in ("check","pre","fit")
    for k in sys.argv[3:]:phase(Path(sys.argv[1]),int(k),sys.argv[2])
