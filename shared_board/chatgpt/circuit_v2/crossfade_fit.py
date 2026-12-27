"""CROSSFADE. Deterministic matched lesson order, original spelling surface, no held labels."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import threader2_fit as prev
import crossfade_cases as c
import crossfade_cell as cell
from threader2_fit import guard,checkpoint,snapshot,fingerprint,sha,save,read,pin,torch,F,studio
from crossfade_cases import ARMS,STEPS
import batonr_fit as parent
from loom_counts import rows
import footlightsr_fit as reference
DECK="203267f4affee7579aa6e2a4ad82e86d36c812bf0837789b1de6ffe2dba561ef"
COURSE=("9d06ad1f4ee566badc3892b82a2d1a92b4738e583bc921c5682b7db59a828c62",
        "4574a0a76f6712ebc02ed0c3e56e095734949aadf59e008c077dd4f25f51ca47",
        "4f2d8b41c9f7f5ce216d5e6e4a7ce07c213d40a8df41218073dcaee071e54440")
BUDGET=((344438,568960),(344590,568672),(343930,565856))


def scripts():
    return {**reference.scripts(),**{k:sha(Path(__file__).with_name(k+".py"))for k in
             ("crossfade_fit","crossfade_cell","crossfade_cases","footlights_cases")}}


def path(home,i,arm=None):
    assert i in (1,2,3)and arm in (None,*ARMS)
    d=home/"v2crossfade28"/str(i)/(arm or "")
    assert d==d.resolve()and not any((a/".git").exists()for a in (d,*d.parents))
    return d


def resources(home,start):
    guard(home,start)
    assert sum(p.stat().st_size for p in (home/"v2crossfade28").rglob("*")if p.is_file())<1536*2**20


def build(home,i,arm):
    name,lesson=arm.split("_")
    seed=521041+5101*i
    core,end=parent.load(home,i,name+"_mix")
    r,=[v for v in rows("fits","batonr")if v["seed"]==i and v["arm"]==name+"_mix"]
    assert fingerprint(core.state_dict())==r["model"]and r["checkpoint"]==end["mark"]["file"]
    torch.manual_seed(seed)
    m=cell.Input(core,name,lesson).train()
    cfg=dict(seed=i,initial=seed,first=fingerprint(m.state_dict()),arm=arm,kind=name,course=lesson,
             writer=r["writer"],surface=r["surface"],parent=r["model"],practice=COURSE[i-1],
             total=cell.PARAMETERS[name],live=BUDGET[i-1][0],padded=BUDGET[i-1][1],
             rate=.001,steps=STEPS,clip=1.,batch=c.BATCH,engine=str(torch.__version__).split("+")[0],
             deck=DECK,scripts=scripts())
    return m,cfg


def batch(surface,examples,lesson):
    x,valid,plain,edges=cell.material(surface,[u for u,_,_ in examples])
    assert lesson in c.COURSES
    inputs=torch.cat((x,edges),2)
    assert x.size(2)==39 and valid.all(0)[0] and len(examples)==32
    target=torch.zeros(len(examples),x.size(1)+1)
    for j,(_,values,_)in enumerate(examples):
        target[j,list(values)]=1./len(values)
    assert not target[:,1:][~valid].any()and torch.allclose(target.sum(1),torch.ones(len(examples)))
    return inputs,valid,target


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
    model,cfg=build(home,i,arm)
    opt=torch.optim.Adam(model.parameters(),lr=cfg["rate"],foreach=False)
    if phase=="check":
        x,mask,z=packet[0]
        assert torch.equal(model(x,mask),model.core(x[:,:,:39],mask))
        record=update(model,opt,packet[0])
        assert record["grad"]>0 and fingerprint(model.state_dict())!=cfg["first"]
        update(model,opt,packet[1])
        assert all(x.grad is not None and x.grad.abs().sum()>0. for x in model.parameters())
        print("CROSSFADE",i,arm,"tested",record["grad"],flush=True)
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
    print("CROSSFADE",i,arm,len(trace),trace[-1]["ok"],round(elapsed,2),flush=True)


def load(home,i,arm,device="cpu"):
    d=path(home,i,arm)
    model,cfg=build(home,i,arm)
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
    course=[c.block(i,j)for j in range(1,STEPS+1)]
    assert pin(course)==COURSE[i-1]
    for label in c.COURSES:
        data=[batch(s,b,label)for b in course]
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
