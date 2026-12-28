"""HEADLAND. Reuse frozen SWITCHMAN feature construction and vary the practice sentences."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import switchman_fit as prior
from switchman_fit import (torch,base,pin,sha,stream,fingerprint,read,save,checkpoint,snapshot,ref,
                           rows,cell,Task,PARAMS,guard,shutil)
import headland_cases as task
from headland_cases import ARMS,ALL,w

ROOT="v2headland28"
DECK="17fb50a6554b6363a15a4a74aeb6fc3cbe5d28350b36119c6a64796576f1dc27"
COURSE=("fbe2c311640cef8ddcea5f0461acef82f486f2496b8894437ba38792f972a752",
        "b6e9a57c22da566244be6d019f15f994683488a9445fa2d637d4177427e6eadc",
        "b669157154e6d8f1e61bc916836bfbdd3695609661972bc475c6f521be9c3d2e")
KEYS=("01a264bfda80314a6149bdc56b40872071a45585a0d0aac807726baee3b14f8e",
      "216d18477b6196624f6970626816c62d18acadb1b9ac57ac8a91478fde474d3f",
      "412398496c5b03d39486c1ecc8b7322870855cc9e11d9e341988699674522e18")


def code():
    return dict(previous=pin(prior.code()),cases=sha(Path(task.__file__)),fit=sha(Path(__file__)))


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
    encoder,_=ref.parent.load(h,i,"return")
    records,=[r for r in rows("fits","archwayr")if r["seed"]==i and r["arm"]=="rc"]
    assert fingerprint(encoder.state_dict())==records["encoder"]and fingerprint(floor.state_dict())==records["floor"]
    assert records["writer"]==ref.studio.evidence(i,"mixed")["model"]
    lessons,hints=task.course(i)
    assert pin(lessons)==COURSE[i-1] and pin(hints)==KEYS[i-1]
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
          parent=records["model"],course=COURSE[i-1],order=pin(stream(i)),observed=sum(int(q[0][2].sum())for q in packets),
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
    earlier=read(prior.place(h,i,a)/"fit.json")["cfg"]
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
    print("HEADLAND",i,a,phase,len(trace),sum(x["lesson"]for x in trace[-128:]),round(elapsed,2),flush=True)


def load(h,i,a):
    d=place(h,i,a)
    pre,end=[read(d/(u+".json"))for u in ("pre","fit")]
    cfg=end["cfg"]
    assert cfg==pre["cfg"]and cfg["arm"]==a and cfg["seed"]==i
    assert cfg["deck"]==DECK and cfg["code"]==code()and cfg["params"]==PARAMS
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
