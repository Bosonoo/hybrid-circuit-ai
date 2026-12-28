"""SEMAPHORE. Reuse frozen SWITCHMAN feature construction and vary the practice sentences."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import headland_fit as prior
from headland_fit import (torch,base,pin,sha,stream,fingerprint,read,save,checkpoint,snapshot,ref,
                           rows,PARAMS,guard,shutil)
import semaphore_cases as task
import semaphore_cell as cell
from semaphore_cell import Task
from semaphore_cases import ARMS,ALL,w

ROOT="v2semaphore28"
DECK="e224ef72bccb96ea1a33620a9bab08e162911d352be005ff35d9c732b8ba3079"
COURSE=(("2d8d0bbb61587302bade8bdc1e0e3ad3ca9795c043ab5e9237192c08e0b06605","56607b8be8ca39ea1875891f23e3b9847cbcde0c093ef11fd5128fc1aa94a726"),
        ("e632373659ee981769395bbeabf9212fb158e6a203e185d0538a28639bdc29d6","2eb28bc3b8dde9dec545c212cc3565c6a09f273f3e03d457b8ef7d4266a903d9"),
        ("9bb8762fabb5424417fa04262b01eab23ee9a191e84cbe2902b67c920265f695","0220a6d220c9c885d876e57c3a1a50ce0ee48e48a9e01e855a9351b8f4578974"))
KEYS=("3a1d12291460a5cfe98431912121f09ff435979c7c4d9fd429ec977ffbe521b6",
      "91d8c01d1c4336af8403099c50a8ed310fdecbceee10e63e3a931055997ffba6",
      "6c8720ecc3a7c2bd75a9dc94c965a73d0dd4290ddd9dd0e6f47bde595e027d41")


def twin(a):return a in ("twin","neutral")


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


def lessons(h,i,mirror):
    start=time.monotonic()
    limit(h,start)
    old,s=base.load_base(h,i)
    floor=base.load(h,i,"keep",old)[0]
    encoder,_=ref.parent.load(h,i,"return")
    records,=[r for r in rows("fits","archwayr")if r["seed"]==i and r["arm"]=="rc"]
    assert fingerprint(encoder.state_dict())==records["encoder"]and fingerprint(floor.state_dict())==records["floor"]
    assert records["writer"]==ref.studio.evidence(i,"mixed")["model"]
    lessons,hints=task.course(i,mirror)
    assert pin(lessons)==COURSE[i-1][mirror] and pin(hints)==KEYS[i-1]
    packets=[]
    for rows0,where in zip(lessons,hints,strict=True):
        facts,subject,depth,questions=zip(*rows0,strict=True)
        with torch.no_grad():
            history=ref.before.book(floor,s,facts)
            before=history[-1].repeat_interleave(4,0)
            for idx,seq in enumerate(facts):
                x=questions[idx][2][0]
                if x in seq:before[4*idx+2]=history[seq.index(x)][idx]
            text,y,_=zip(*(r for four in questions for r in four),strict=True)
            seen=s.lines(text)
            addr=floor.activity(seen)[0]
            obs=ref.cell.sense(encoder,ref.cell.m.observe(seen,addr,before),seen[2])
            packets.append((obs,torch.tensor(y),torch.tensor(where)))
    assert fingerprint(encoder.state_dict())==records["encoder"]and fingerprint(floor.state_dict())==records["floor"]
    limit(h,start)
    return packets,dict(floor=records["floor"],encoder=records["encoder"],writer=records["writer"],
          parent=records["model"],course=COURSE[i-1][mirror],order=pin(stream(i)),observed=sum(int(q[0][2].sum())for q in packets),
          sites=KEYS[i-1],material=fingerprint(packets))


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
    assert fingerprint(packet)==cfg["material"]
    limit(h,begin)
    save(path,dict(cfg=cfg,rows=trace,mark=mark,replay=0 if pre else 10,seconds=elapsed))
    print("SEMAPHORE",i,a,phase,len(trace),sum(x["lesson"]for x in trace[-128:]),round(elapsed,2),flush=True)


def load(h,i,a):
    d=place(h,i,a)
    pre,end=[read(d/(u+".json"))for u in ("pre","fit")]
    cfg=end["cfg"]
    assert cfg==pre["cfg"]and cfg["arm"]==a and cfg["seed"]==i
    assert cfg["deck"]==DECK and cfg["code"]==code()and cfg["params"]==PARAMS
    assert cfg["course"]==COURSE[i-1][twin(a)]and cfg["sites"]==KEYS[i-1]and cfg["order"]==pin(stream(i))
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
        for mirror in (False,True):
            packet,source=lessons(home,i,mirror)
            for a in ARMS:
                if twin(a)==mirror:train(home,i,a,sys.argv[2],packet,source)
            del packet
