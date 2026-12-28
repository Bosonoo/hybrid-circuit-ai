"""SWITCHMAN. Replace only the decision current from frozen ARCHWAYR sites."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import archwayr_fit as ref
from archwayr_fit import checkpoint,snapshot,guard,read,save,fingerprint,pin,sha,torch,base,stream
import switchman_cases as task
from switchman_cases import ARMS,ALL,w
import switchman_cell as cell
from switchman_cell import Task,PARAMS
from loom_counts import rows

ROOT="v2switchman28"
DECK="36d0e6149c2fe270c7a6d08e4611d9413f46ce638d0ed60293d9ad55ce5382c4"
KEYS=("bb2fe3292bde8b519e763e158f90d3191d8ebaa3f692fb1824aa37e6ce274ef1",
      "034d45cc4f6e3da244d84108fb1db48c72b23015cf5472117f3d1eb3654eeab8",
      "5a2f75a3ffbbec4325be8b192a67219938cbf9ebb492543c6608f923768578bb")


def code():
    return dict(parent=pin(ref.code()),cell=sha(Path(cell.__file__)),cases=sha(Path(task.__file__)),fit=sha(Path(__file__)))


def place(h,i,a=""):
    d=h/ROOT/str(i)/a
    assert h.is_dir()and h.resolve()==h and i in (1,2,3)and a in ("",*ARMS)
    assert d.resolve()==d and not any((q/".git").exists()for q in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def limit(h,start):
    guard(h,start)
    assert sum(p.stat().st_size for p in (h/ROOT).rglob("*")if p.is_file())<768*2**20


def lessons(h,i):
    start=time.monotonic()
    limit(h,start)
    old,s=base.load_base(h,i)
    floor=base.load(h,i,"keep",old)[0]
    groups,info=ref.source(h,i,"rc",floor,s)
    records,=[r for r in rows("fits","archwayr")if r["seed"]==i and r["arm"]=="rc"]
    assert all(info[k]==records[q] for k,q in (("writer","writer"),("floor","floor"),("encoder","encoder"),
                ("order","schedule"),("payload","observed"),("practice","practice")))
    hints=[]
    for t in range(w.COUNT):
        h0=[task.label(x,y)for _,_,_,turn in w.study(i,t)for x,y,_ in turn]
        hints.append(h0)
    assert pin(hints)==KEYS[i-1]
    used=[(obs,y,torch.tensor(where))for (obs,y,*_),where in zip(groups,hints,strict=True)]
    assert all((y.ge(2)==h0.ge(0)).all()and len(y)==32 for _,y,h0 in used)
    limit(h,start)
    return used,dict(floor=info["floor"],encoder=info["encoder"],writer=info["writer"],parent=records["model"],
             course=info["practice"],order=info["order"],observed=info["payload"],sites=KEYS[i-1],material=fingerprint(used))


def train(h,i,a,phase,packet,info):
    begin=time.monotonic()
    limit(h,begin)
    d=place(h,i,a)
    assert phase in ("pre","fit")
    pre=phase=="pre"
    path=d/(phase+".json")
    seed=194983+i*557
    torch.manual_seed(seed)
    net=Task(a).train()
    cfg=dict(seed=i,arm=a,init=seed,params=PARAMS,lr=.004,steps=w.STEPS,deck=DECK,code=code(),
        engine=str(torch.__version__),start=fingerprint(net.state_dict()),**info)
    if path.exists():
        obj=read(path)
        assert obj["cfg"]==cfg
        checkpoint(d,100 if pre else w.STEPS,cfg,obj["mark"])
        return
    opt=torch.optim.Adam(net.parameters(),lr=cfg["lr"],foreach=False)
    trace=[]
    if not pre:
        before=read(d/"pre.json")
        assert before["cfg"]==cfg and len(before["rows"])==110
        saved=checkpoint(d,100,cfg,before["mark"])
        net.load_state_dict(saved["net"],strict=True)
        opt.load_state_dict(saved["opt"])
        trace=before["rows"][:100]
        assert saved["log"]==pin(trace)
    schedule=stream(i)
    assert pin(schedule)==cfg["order"]
    for j in range(1+len(trace),111 if pre else w.STEPS+1):
        b=schedule[j-1]
        opt.zero_grad(set_to_none=True)
        loss,row=cell.train_loss(net,packet[b])
        assert loss.isfinite()
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,foreach=False,error_if_nonfinite=True)
        opt.step()
        row.update(j=j,index=b,norm=round(float(norm)*1.e6))
        if j==1 or 100<=j<=110 or j%128==0:
            row.update(model=fingerprint(net.state_dict()),optimizer=fingerprint(opt.state_dict()))
            limit(h,begin)
        if not pre and j<=110:assert row==before["rows"][j-1]
        trace.append(row)
        if j in (100,w.STEPS):mark=snapshot(d,j,dict(step=j,cfg=cfg,net=net.state_dict(),opt=opt.state_dict(),log=pin(trace)))
    elapsed=time.monotonic()-begin
    assert fingerprint(packet)==cfg["material"]
    limit(h,begin)
    save(path,dict(cfg=cfg,rows=trace,mark=mark,replay=0 if pre else 10,seconds=elapsed))
    print("SWITCHMAN",i,a,phase,len(trace),sum(x["lesson"]for x in trace[-128:]),round(elapsed,2),flush=True)


def load(h,i,a):
    d=place(h,i,a)
    pre,end=[read(d/(u+".json"))for u in ("pre","fit")]
    cfg=end["cfg"]
    assert cfg==pre["cfg"]and cfg["arm"]==a and cfg["seed"]==i
    assert cfg["deck"]==DECK and cfg["code"]==code()and cfg["params"]==PARAMS
    assert cfg["course"]==ref.LESSONS[i-1]and cfg["sites"]==KEYS[i-1]and cfg["order"]==pin(stream(i))
    assert len(end["rows"])==w.STEPS and end["rows"][:110]==pre["rows"]and end["replay"]==10
    assert cfg["engine"]==str(torch.__version__)
    for log,k in ((pre,100),(end,w.STEPS)):
        q=checkpoint(d,k,cfg,log["mark"])
        assert q["log"]==pin(log["rows"][:k])and fingerprint(q["net"])==log["rows"][k-1]["model"]
    net=Task(a)
    net.load_state_dict(q["net"],strict=True)
    return net.eval().requires_grad_(False),end


def setup():
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    assert task.manifest()==DECK


if __name__=="__main__":
    setup()
    home=Path(sys.argv[1])
    for arg in sys.argv[3:]:
        i=int(arg)
        packet,source=lessons(home,i)
        for a in ARMS:train(home,i,a,sys.argv[2],packet,source)
        del packet
