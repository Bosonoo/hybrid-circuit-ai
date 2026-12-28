"""FARSHORE. Hold every HEADLAND input and initial weight fixed. Extra marks only in training."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import headland_fit as prior
from headland_fit import (torch,base,pin,sha,stream,fingerprint,read,save,checkpoint,snapshot,ref,
                          rows,PARAMS,guard,shutil,COURSE,KEYS)
import farshore_cases as task
import farshore_cell as cell
from farshore_cell import Task
from farshore_cases import ARMS,ALL,w

ROOT="v2farshore28"
DECK="3e9ca9c4971b4f51914b534dce8fee1a31bc671979565bd09e5210bb1fbb7cf7"
MARKS=("dfa69d83e60a3ab718146ab31d8a17bb425c1e3a05177ee51107953bf02f8d30",
       "c9065646fe73287d19ba703de313f79c1ed3d6299b72d81414632404c2f9b2b1",
       "1b4e0ab1c4e173b452a1e60489d1bb3c1e374e504986114cb707a37973571ef4")


def code():
    return dict(previous=pin(prior.code()),cases=sha(Path(task.__file__)),cell=sha(Path(cell.__file__)),
                fit=sha(Path(__file__)))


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
    packet,info=prior.lessons(h,i)
    marks=task.targets(i)
    before=read(prior.place(h,i,"bound")/"fit.json")["cfg"]
    assert pin(marks)==MARKS[i-1]and all(before[k]==v for k,v in info.items())
    full=[(*data,torch.tensor(mark))for data,mark in zip(packet,marks,strict=True)]
    return full,dict(**info,negative=MARKS[i-1],extra=fingerprint(full))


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
    earlier=read(prior.place(h,i,"bound")/"fit.json")["cfg"]
    assert all(cfg[k]==earlier[k]for k in ("floor","writer","encoder","order","params","lr","start","steps","parent","init"))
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
    assert fingerprint(packet)==cfg["extra"]
    limit(h,begin)
    save(path,dict(cfg=cfg,rows=trace,mark=mark,replay=0 if pre else 10,seconds=elapsed))
    print("FARSHORE",i,a,phase,len(trace),sum(x["lesson"]for x in trace[-128:]),round(elapsed,2),flush=True)


def load(h,i,a):
    d=place(h,i,a)
    pre,end=[read(d/(u+".json"))for u in ("pre","fit")]
    cfg=end["cfg"]
    assert cfg==pre["cfg"]and cfg["arm"]==a and cfg["seed"]==i
    assert cfg["deck"]==DECK and cfg["code"]==code()and cfg["params"]==PARAMS
    assert cfg["negative"]==MARKS[i-1]
    assert cfg["course"]==COURSE[i-1]and cfg["sites"]==KEYS[i-1]and cfg["order"]==pin(stream(i))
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
