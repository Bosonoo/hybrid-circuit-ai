"""UPBEATR. One controlled current in the existing mixer. CPU training only."""
from pathlib import Path
import sys,time,random,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
from farthread_fit import checkpoint,snapshot,read,save,fingerprint,sha,studio
import upbeatr_cases as w
import upbeat_cell as cell
from upbeat_cell import Gate,PARAMETERS,ARMS,torch,F
from upbeatr_cases import pin

LESSONS=("e1b33d0e7fc32dd0a2964e9cdd1c13871d42cc0bd1f87e2301829b80b7c0a7f6",
         "ffb6b5f5baf2e99e585807eb558cd0f0b88b9de43ddeb33e066863fd6d8eebb9",
         "305c63ada11aaaef52114f066d14601476786815f359eb61186179291dda9235")
DECK="1bf33f88c88f2c12c3278d0a32cceb5d9fe89b611da7c978e3c27108e1ec9ee7"
CHECK="9b458c5454f88477529f65b8a2f937f12008a60276bab44beb3eeb4518ee64fe"


def code():
    return {k:sha(Path(__file__).with_name(k+".py"))for k in
        ("upbeatr_fit","upbeatr_cases","upbeat_cases","upbeat_cell","loom_cell","farthread_fit","mixing_studio")}


def path(home,i,arm=None):
    assert i in (1,2,3)and home.is_dir()and arm in (None,*ARMS,"parent")
    d=home/"v2upbeatr27"/str(i)/(arm or "")
    assert d==d.resolve()and not any((a/".git").exists()for a in (d,*d.parents))
    return d


def guard(home,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(home).free>=17*2**30


def stream(i):
    r=random.Random(6371907+41*i)
    return [at for _ in range(w.STEPS//w.COUNT)for at in r.sample(range(w.COUNT),w.COUNT)]


def make(surface,rows):
    x,_,v=surface.lines([u for u,y in rows])
    assert x.size(2)>=32 and v.all(0)[0]
    return x[:,:,:32].clone(),v,torch.tensor([y for u,y in rows])


def get_surface(home,i):
    actor=studio.load_model(home,i,"mixed")
    actor.surface.mem={}
    return actor.surface


def lesson(home,i):
    surface=get_surface(home,i)
    work=list(w.samples(i))
    assert len(work)==w.COUNT and pin(work)==LESSONS[i-1]
    program=stream(i)
    assert len(program)==w.STEPS
    source=studio.evidence(i,"mixed")
    queued=[make(surface,batch)for batch in work]
    first=dict(writer=source["model"],code=code(),practice=pin(work),order=pin(program),agenda=pin(queued_meta(queued)),
               steps=w.STEPS,batch=w.BATCH,lr=.004,clip=1,engine=str(torch.__version__),i=i,
               view=fingerprint(surface.body),payload=fingerprint(queued))
    return queued,first


def queued_meta(queued):
    return [list(q[0].shape)for q in queued]


def update(model,opt,data):
    x,v,y=data
    opt.zero_grad(set_to_none=True)
    scores=model(x,v)
    loss=F.cross_entropy(scores,y)
    assert loss.isfinite()
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True,foreach=False)
    opt.step()
    return dict(loss=float(loss.detach()),norm=float(norm),ok=int((scores.argmax(1)==y).sum()),
                seen=int(v.sum()),padded=v.numel())


def fit(home,i,a,phase,packet,source):
    assert a in ARMS and phase in ("pre","fit")
    start=time.monotonic()
    guard(home,start)
    d=path(home,i,a)
    d.mkdir(exist_ok=True,parents=True)
    dest=d/(phase+".json")
    seed=670331+i*3109
    torch.manual_seed(seed)
    model=Gate(a)
    cfg=dict(source,seed=seed,arm=a,added=PARAMETERS[a],first=fingerprint(model.state_dict()))
    opt=torch.optim.Adam(model.parameters(),lr=.004,foreach=False)
    early=phase=="pre"
    if dest.exists():
        obj=read(dest)
        assert obj["cfg"]==cfg
        checkpoint(d,100 if early else w.STEPS,cfg,obj["mark"])
        return
    order=stream(i)
    trace=[]
    if not early:
        pre=read(d/"pre.json")
        assert pre["cfg"]==cfg and len(pre["rows"])==110
        saved=checkpoint(d,100,cfg,pre["mark"])
        model.load_state_dict(saved["net"],strict=True)
        opt.load_state_dict(saved["opt"])
        trace.extend(pre["rows"][:100])
        assert saved["log"]==pin(trace)
    for j in range(len(trace)+1,111 if early else w.STEPS+1):
        record=update(model,opt,packet[order[j-1]])
        record.update(j=j,index=order[j-1])
        if j in (1,100,w.STEPS)or 101<=j<=110 or j%128==0:
            record.update(model=fingerprint(model.state_dict()),optimizer=fingerprint(opt.state_dict()))
            guard(home,start)
        if not early and 101<=j<=110:assert record==pre["rows"][j-1]
        trace.append(record)
        if j in (100,w.STEPS):
            mark=snapshot(d,j,dict(step=j,cfg=cfg,net=model.state_dict(),opt=opt.state_dict(),log=pin(trace)))
    guard(home,start)
    elapsed=time.monotonic()-start
    save(dest,dict(cfg=cfg,mark=mark,rows=trace,replay=0 if early else 10,seconds=elapsed))
    print("UPBEATR",i,a,phase,len(trace),round(trace[-1]["loss"],5),round(elapsed,3),flush=True)


def load(home,i,arm,device="cpu"):
    d=path(home,i,arm)
    pre,end=[read(d/f"{x}.json")for x in ("pre","fit")]
    cfg=end["cfg"]
    assert cfg==pre["cfg"]and cfg["arm"]==arm and cfg["i"]==i
    assert cfg["code"]==code()and cfg["added"]==PARAMETERS[arm]and end["replay"]==10
    assert cfg["writer"]==studio.evidence(i,"mixed")["model"]and cfg["practice"]==LESSONS[i-1]
    assert cfg["order"]==pin(stream(i))and cfg["steps"]==w.STEPS
    assert cfg["engine"].split("+")[0]==str(torch.__version__).split("+")[0]
    assert len(end["rows"])==w.STEPS and len(pre["rows"])==110 and pre["rows"]==end["rows"][:110]
    for f,j in ((pre,100),(end,w.STEPS)):
        r=checkpoint(d,j,cfg,f["mark"])
        assert r["log"]==pin(f["rows"][:j])and fingerprint(r["net"])==f["rows"][j-1]["model"]
    model=Gate(arm)
    model.load_state_dict(r["net"],strict=True)
    return model.eval().requires_grad_(False).to(device),end


def phase(home,i,key):
    start=time.monotonic()
    packet,source=lesson(home,i)
    for a in ARMS:fit(home,i,a,key,packet,source)
    guard(home,start)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for tag in sys.argv[3:]:phase(Path(sys.argv[1]),int(tag),sys.argv[2])
