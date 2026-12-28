"""YARDARM. Fit only the signed choice of response style using practice line currents."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import fairlead_fit as base
import yardarm_cell as cell
import yardarm_cases as tasks
from yardarm_cases import ARMS,pin,STEPS
from yardarm_cell import PARAMS,Style,torch
from fairlead_fit import tr,read,sha,save,fingerprint,stream,snapshot,checkpoint
from letterhead_cases import seal
from letterhead_run import FIX as DECK

ROOT="v2yardarm28"
COURSE=("6f284f3c7aae4d34fbb33973688e6ab913e0adeeb04c09e642d2cde8ce7c1453",
        "93de9e0d3124cdd99ced6ed59d07ac7bb134bbef041e592b7f487fc8460c113a",
        "48eae5bb112ff4b34c6e40e9e5b820f3a5369280d5952da628c228e69b45ce87")


def code():
    return dict(earlier=pin(base.code()),course=sha(Path(tasks.__file__)),
        cell=sha(Path(cell.__file__)),fit=sha(Path(__file__)))


def place(h,i,arm=""):
    assert i in (1,2,3)and arm in ("",*ARMS)and h.is_dir()and h.resolve()==h
    d=h/ROOT/str(i)/arm
    assert d==d.resolve()and not any((p/".git").exists()for p in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def guard(h,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(h).free>17*2**30
    assert sum(p.stat().st_size for p in (h/ROOT).rglob("*")if p.is_file())<2**31


def seen(layer,surface):
    return dict(receiver=fingerprint(layer.state_dict()),body=fingerprint((surface.key,surface.body,surface.book)))


@torch.no_grad()
def packets(h,out,i,t):
    stack,_,_,info=tr.old.source(h,out,i)
    _,layer,surface,_,_=stack
    marks=seen(layer,surface)
    samples=tasks.course(i)
    assert pin(samples)==COURSE[i-1]
    mat=[]
    for batch in samples:
        lines,y,rev=zip(*batch,strict=True)
        words,_,valid=surface.lines(lines)
        seq=cell.observe(layer,words,valid)
        mat.append((seq,torch.tensor(y),torch.tensor(rev)))
    assert seen(layer,surface)==marks
    order=stream(i)
    assert len(order)==STEPS and all(sorted(order[k:k+128])==list(range(128))for k in range(0,STEPS,128))
    guard(h,t)
    return mat,dict(source=pin(info),course=pin(samples),data=fingerprint(mat),
               order=pin(order),pieces=sum(int(p[0][1].sum())for p in mat)*8,**marks)


def teach(net,packet,arm):
    (x,valid),y,z=packet
    evidence=net(x,valid)
    target=z if arm=="permuted"else y
    loss=torch.nn.functional.cross_entropy(evidence,target)
    decision=evidence.argmax(1)
    return loss,dict(n=len(y),pieces=int(valid.sum()),yes=int((target==decision).sum()),
        original=int((y==decision).sum()),cost=round(float(loss.detach())*1.e6))


def fit(h,i,phase,arm,material,info,t):
    assert phase in ("pre","fit")
    d=place(h,i,arm)
    dest=d/(phase+".json")
    pre=phase=="pre"
    ident=1053089+i*657
    torch.manual_seed(ident)
    net=Style().train()
    cfg=dict(seed=i,init=ident,arm=arm,steps=STEPS,n=PARAMS,lr=.004,engine=str(torch.__version__),
              deck=DECK,code=code(),start=fingerprint(net.state_dict()),**info)
    if dest.exists():
        state=read(dest)
        assert cfg==state["cfg"]
        checkpoint(d,100 if pre else STEPS,cfg,state["mark"])
        return
    opt=torch.optim.Adam(net.parameters(),lr=cfg["lr"],foreach=False)
    trace=[]
    if not pre:
        warm=read(d/"pre.json")
        assert warm["cfg"]==cfg and len(warm["rows"])==110
        q=checkpoint(d,100,cfg,warm["mark"])
        net.load_state_dict(q["net"],strict=True)
        opt.load_state_dict(q["opt"])
        trace=warm["rows"][:100]
        assert q["log"]==pin(trace)
    order=stream(i)
    start=time.monotonic()
    for j in range(1+len(trace),111 if pre else STEPS+1):
        k=order[j-1]
        opt.zero_grad(set_to_none=True)
        loss,row=teach(net,material[k],arm)
        assert loss.isfinite()
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,foreach=False,error_if_nonfinite=True)
        opt.step()
        row.update(step=j,batch=k,norm=round(float(norm)*1.e6))
        if j==1 or 100<=j<=110 or j%128==0:
            row.update(model=fingerprint(net.state_dict()),optimizer=fingerprint(opt.state_dict()))
            guard(h,t)
        if not pre and j<=110:assert row==warm["rows"][j-1]
        trace.append(row)
        if j in (100,STEPS):mark=snapshot(d,j,dict(step=j,cfg=cfg,net=net.state_dict(),opt=opt.state_dict(),log=pin(trace)))
    elapsed=time.monotonic()-start
    assert fingerprint(material)==cfg["data"]
    if not pre:assert sum(x["pieces"]for x in trace)==cfg["pieces"]
    save(dest,dict(cfg=cfg,rows=trace,mark=mark,seconds=elapsed,replay=0 if pre else 10))
    print("YARDARM",i,arm,j,trace[-1]["model"][:12],trace[-1]["yes"],round(elapsed,2),flush=True)


def load(h,i,a):
    d=place(h,i,a)
    x,y=(read(d/(k+".json"))for k in ("pre","fit"))
    cfg=x["cfg"]
    assert cfg==y["cfg"]and cfg["seed"]==i and cfg["arm"]==a
    assert cfg["code"]==code()and cfg["n"]==PARAMS and cfg["deck"]==DECK
    assert cfg["course"]==COURSE[i-1]and cfg["lr"]==.004 and cfg["steps"]==STEPS
    assert cfg["order"]==pin(stream(i)) and cfg["engine"].split("+")[0]==str(torch.__version__).split("+")[0]
    assert x["rows"]==y["rows"][:110]and len(x["rows"])==110 and len(y["rows"])==STEPS and y["replay"]==10
    for r,k in ((x,100),(y,STEPS)):
        obj=checkpoint(d,k,cfg,r["mark"])
        assert obj["log"]==pin(r["rows"][:k])and fingerprint(obj["net"])==r["rows"][k-1]["model"]
    net=Style()
    net.load_state_dict(obj["net"],strict=True)
    return net.eval().requires_grad_(False),y


def setup():
    tr.pa.fit.setup()
    assert seal()==DECK and sys.flags.isolated and not sys.flags.optimize


def phase(h,out,i,mode):
    t=time.monotonic()
    place(h,i)
    guard(h,t)
    material,info=packets(h,out,i,t)
    for a in ARMS:fit(h,i,mode,a,material,info,t)
    if mode=="fit":
        first,second=[load(h,i,a)[1]for a in ARMS]
        assert first["cfg"]["start"]==second["cfg"]["start"]
        assert all(first["cfg"][k]==second["cfg"][k]for k in info)
        for tag in ("batch","pieces"):
            assert [r[tag]for r in first["rows"]]==[r[tag]for r in second["rows"]]
        print("YARDARM matching exposure and restart",i,info["pieces"],flush=True)
    guard(h,t)


if __name__=="__main__":
    setup()
    for v in sys.argv[4:]:phase(Path(sys.argv[1]),Path(sys.argv[2]),int(v),sys.argv[3])
