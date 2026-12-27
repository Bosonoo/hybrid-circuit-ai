"""BATON. Deterministic matched lesson order, original spelling surface, no held labels."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import threader2_fit as prev
import baton_cases as c
import baton_cell as cell
from threader2_fit import guard,checkpoint,snapshot,fingerprint,sha,save,read,pin,torch,F,studio
from baton_cases import ARMS,STEPS
DECK="7020516858770be711fc908e3a55d8fb9d31c626d990c6cf4e092e9b6edd6f07"
COURSE=(("0f65d3903a1b16ab7879b0c81ed309db95e3783d0115947c012d313f28eaa4d3","3cfc535f8b7960d1a04cc8bff7f2d2bcf1b54d8f4ad684f5a52508d0e679cd2e"),
        ("5dd0b82bb6b49b2c1333e01244710fba5300da417411d5f055126d41f77ba627","7e0045342d1e3b4c04d1f81a063b778aaeb86c195bcc76ad1a60d1f8bad4022e"),
        ("50efd77ac69a6399077fc7970a19d61a8f13e332a514f4f2fdfe9e3a82150e8b","4d944fde44ace3cc1b1b2303edd0f353f4556aa23d39073642719f511584b87c"))
BUDGET=((198866,356352),(197996,354464),(197684,357696))


def scripts():
    return {**prev.code(),**{k:sha(Path(__file__).with_name(k+".py"))for k in
             ("baton_fit","baton_cell","baton_cases","promptbook_cases","threader2_fit")}}


def path(home,i,arm=None):
    assert i in (1,2,3)and arm in (None,*ARMS)
    d=home/"v2baton28"/str(i)/(arm or "")
    assert d==d.resolve()and not any((a/".git").exists()for a in (d,*d.parents))
    return d


def resources(home,start):
    guard(home,start)
    assert sum(p.stat().st_size for p in (home/"v2baton28").rglob("*")if p.is_file())<2**30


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
        print("BATON",i,arm,"tested",record["grad"],flush=True)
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
    print("BATON",i,arm,len(trace),trace[-1]["ok"],round(elapsed,2),flush=True)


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
