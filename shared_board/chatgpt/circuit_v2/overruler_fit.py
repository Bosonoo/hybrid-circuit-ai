"""OVERRULER. Reuse frozen SWITCHMAN feature construction and cross the return with adaptation of rank and hop decisions."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import semaphore_fit as prior
from headland_fit import (torch,base,pin,sha,stream,fingerprint,read,save,checkpoint,snapshot,ref,
                           rows,PARAMS,guard,shutil)
import overrule_cases as task
import overruler_cell as cell
from overruler_cell import Task,ARMS,ALL,EXPAND
from overrule_cases import w

ROOT="v2overruler28"
DECK="91d2545b21f7cc1307c838b05c7c2fd7e17082a10bb70ce05b51ee850075ab44"
EXTRA=("48e33edecd4705952c04e9becd382df6c50d06e3ff0eae5a87ce0a294172f62a",
       "6be621f42e0a13088b0ad1384e1a095c29ca798ff743e799d953ade47bafe1a0",
       "4303ab53d1ea365647c4c204bbccf348038f7d55373df7e4ef5da8c36314ccce")
COURSE=tuple((prior.COURSE[k][1],v)for k,v in enumerate(EXTRA))
KEYS=("3a1d12291460a5cfe98431912121f09ff435979c7c4d9fd429ec977ffbe521b6",
      "91d8c01d1c4336af8403099c50a8ed310fdecbceee10e63e3a931055997ffba6",
      "6c8720ecc3a7c2bd75a9dc94c965a73d0dd4290ddd9dd0e6f47bde595e027d41")


def twin(a):return a in ARMS


def body(net,a):
    varying=("intent.","gain.","select.","kind.")if a in EXPAND else ("intent.","gain.")
    return fingerprint({k:p.detach()for k,p in net.named_parameters()if not k.startswith(varying)})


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
    parent,source=prior.load(h,i,"twin")
    init=net.load_state_dict(parent.state_dict(),strict=False)
    assert init.missing_keys==["gain.weight"]and not init.unexpected_keys and not net.gain.weight.any()
    fixed=body(net,a)
    with torch.no_grad():
        for probe,_,_ in packet[:4]:
            assert all(torch.equal(x,y)for x,y in zip(parent(probe),net(probe),strict=True))
    cfg=dict(seed=i,arm=a,init=seed,params=cell.active(a),lr=.004,steps=w.STEPS,deck=DECK,code=code(),
        body=fixed,previous=source["mark"]["file"],original=fingerprint(parent.state_dict()),
        engine=str(torch.__version__),start=fingerprint(net.state_dict()),**info)
    earlier=source["cfg"]
    assert all(cfg[k]==earlier[k]for k in ("floor","writer","encoder","order","lr","steps","parent","init"))
    assert cfg["original"]==source["rows"][-1]["model"]
    if not twin(a):assert cfg["material"]==earlier["material"]
    if path.exists():
        obj=read(path)
        assert obj["cfg"]==cfg
        checkpoint(d,100 if pre else w.STEPS,cfg,obj["mark"])
        return
    opt=torch.optim.Adam([p for p in net.parameters()if p.requires_grad],lr=cfg["lr"],foreach=False)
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
        if j==1 or j==w.STEPS:
            assert all((p.grad is not None)==p.requires_grad for p in net.parameters())
            assert net.gain.weight.grad.norm()>0
            if a in EXPAND:assert net.select.weight.grad.norm()>0 and net.kind.weight.grad.norm()>0
        opt.step()
        row.update(j=j,index=b,norm=round(float(norm)*1.e6))
        if j==1 or 100<=j<=110 or j%128==0:
            row.update(model=fingerprint(net.state_dict()),optimizer=fingerprint(opt.state_dict()))
            limit(h,begin)
        if not pre and j<=110:assert row==before["rows"][j-1]
        trace.append(row)
        if j in (100,w.STEPS):mark=snapshot(d,j,dict(step=j,cfg=cfg,net=net.state_dict(),opt=opt.state_dict(),log=pin(trace)))
    elapsed=time.monotonic()-begin
    assert fingerprint(packet)==cfg["material"]and body(net,a)==fixed
    limit(h,begin)
    save(path,dict(cfg=cfg,rows=trace,mark=mark,replay=0 if pre else 10,seconds=elapsed))
    print("OVERRULER",i,a,phase,len(trace),sum(x["lesson"]for x in trace[-128:]),round(elapsed,2),flush=True)


def load(h,i,a):
    d=place(h,i,a)
    pre,end=[read(d/(u+".json"))for u in ("pre","fit")]
    cfg=end["cfg"]
    assert cfg==pre["cfg"]and cfg["arm"]==a and cfg["seed"]==i
    assert cfg["deck"]==DECK and cfg["code"]==code()and cfg["params"]==cell.active(a)
    assert cfg["course"]==COURSE[i-1][twin(a)]and cfg["sites"]==KEYS[i-1]and cfg["order"]==pin(stream(i))
    assert len(end["rows"])==w.STEPS and end["rows"][:110]==pre["rows"]and end["replay"]==10
    assert cfg["engine"]==str(torch.__version__)
    for log,k in ((pre,100),(end,w.STEPS)):
        q=checkpoint(d,k,cfg,log["mark"])
        assert q["log"]==pin(log["rows"][:k])and fingerprint(q["net"])==log["rows"][k-1]["model"]
    net=Task(a)
    net.load_state_dict(q["net"],strict=True)
    assert body(net,a)==cfg["body"]
    parent,proof=prior.load(h,i,"twin")
    assert proof["mark"]["file"]==cfg["previous"]and cfg["original"]==proof["rows"][-1]["model"]
    assert body(parent,a)==cfg["body"]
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
        for mirror in (True,):
            packet,source=lessons(home,i,mirror)
            for a in ARMS:
                if twin(a)==mirror:train(home,i,a,sys.argv[2],packet,source)
            del packet
