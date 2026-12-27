"""MARQUETRY. One controlled current in the existing mixer. CPU training only."""
from pathlib import Path
import sys,time,random,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
from farthread_fit import checkpoint,snapshot,read,save,fingerprint,sha,studio
import marquetry_cases as w
import marquetry_cell as cell
from marquetry_cell import Gate,PARAMETERS,ARMS,torch,F
from threader_cases import pin

LESSONS=("2b04d78d98e07b498cd7f1bb264d70168dc9cf95a470eb09d7acc8b377303f03",
         "d5ac2cc9d96c34de21d5495e07564071bfbc6d22ab7b615efeaa99d79b6eba3f",
         "ce1582567d383519989496eb2c70422582b41bf2a51184a4b7cea044bc7a62c5")
DECK="c460a5ececca3deea647f1f4d6721f8829e483988b2aa547787c98b794d60888"


def code():
    return {k:sha(Path(__file__).with_name(k+".py"))for k in
        ("marquetry_fit","marquetry_cases","marquetry_cell","latchkey_cell","latchkey_cases","threader2_cases","threader_cases","threader_cell","upbeat_cell","upbeat_cases","upbeatr_cases",
         "batiste_cases","brocade_cell","loom_cell","farthread_fit","mixing_studio")}


def path(home,i,arm=None):
    assert i in (1,2,3)and home.is_dir()and arm in (None,*ARMS,"parent")
    d=home/"v2marquetry27"/str(i)/(arm or "")
    assert d==d.resolve()and not any((a/".git").exists()for a in (d,*d.parents))
    return d


def guard(home,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(home).free>=17*2**30


def stream(i):
    r=random.Random(1351927+73*i)
    return [at for _ in range(w.STEPS//w.COUNT)for at in r.sample(range(w.COUNT),w.COUNT)]


@torch.no_grad()
def make(actor,rows):
    s=actor.surface
    floor=actor.net.floor
    pre,lines,y,z=zip(*rows,strict=True)
    empty=floor.initial(len(rows))
    history=s.lines([q or "Just listen."for q in pre])
    bank=floor(empty,history)[0]*torch.tensor([bool(q)for q in pre])[:,None,None]
    seen=s.lines(lines)
    addr=floor.activity(seen)[0]
    x=cell.observe(seen,addr,bank)
    v=seen[2]
    assert x.size(2)==40 and v.all(0)[0]and torch.isfinite(x).all()
    assert x[:,:,-1].min()>=0. and x[:,:,-1].max()<=1.
    assert not x.requires_grad and len(rows)==w.BATCH
    return x.contiguous().clone(),v,torch.tensor(y),torch.tensor(z)


def lesson(home,i):
    actor=studio.load_model(home,i,"mixed")
    actor.surface.mem={}
    work=list(w.course(i))
    assert len(work)==w.COUNT and pin(work)==LESSONS[i-1]
    program=stream(i)
    assert len(program)==w.STEPS
    source=studio.evidence(i,"mixed")
    assert source["model"]==fingerprint(actor.net.state_dict())
    queued=[make(actor,batch)for batch in work]
    assert source["model"]==fingerprint(actor.net.state_dict())
    first=dict(writer=source["model"],code=code(),practice=pin(work),order=pin(program),agenda=pin(queued_meta(queued)),
               steps=w.STEPS,batch=w.BATCH,lr=.004,clip=1,engine=str(torch.__version__),i=i,
               view=fingerprint(actor.surface.body),payload=fingerprint(queued))
    return queued,first


def queued_meta(queued):
    return [list(q[0].shape)for q in queued]


def update(model,opt,data):
    x,v,y,z=data
    opt.zero_grad(set_to_none=True)
    scores,focus=model(x,v)
    loss=F.cross_entropy(scores,y)+F.cross_entropy(focus,z,ignore_index=-1)
    assert loss.isfinite()
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True,foreach=False)
    opt.step()
    return dict(loss=float(loss.detach()),norm=float(norm),ok=int((scores.argmax(1)==y).sum()),
                seen=int(v.sum()),padded=v.numel(),addresses=int((focus.argmax(1)==z).sum()),
                active=int(z.ge(0).sum()))


def fit(home,i,a,phase,packet,source):
    assert a in ARMS and phase in ("pre","fit")
    start=time.monotonic()
    guard(home,start)
    d=path(home,i,a)
    d.mkdir(exist_ok=True,parents=True)
    assert phase in ("pre","fit")
    dest=d/(phase+".json")
    seed=764831+i*3251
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
    print("MARQUETRY",i,a,phase,len(trace),round(trace[-1]["loss"],5),round(elapsed,3),flush=True)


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
    for tag in sys.argv[3:]:
        bits=tag.split("/")
        assert len(bits)in (1,2)
        i=int(bits[0])
        if len(bits)==1:phase(Path(sys.argv[1]),i,sys.argv[2])
        else:
            home=Path(sys.argv[1])
            packet,source=lesson(home,i)
            fit(home,i,bits[1],sys.argv[2],packet,source)
