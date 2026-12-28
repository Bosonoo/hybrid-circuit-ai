"""Calibrate a first/terminal command on the tool author's own contacts."""
from pathlib import Path
import time,shutil,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import trimtab_run as tr
import headland_fit as source
import fairlead_cell as cell
import fairlead_cases as tasks
from fairlead_cases import learning,STEPS,ARMS,pin,label
from headland_fit import snapshot,checkpoint,stream,read,save,sha,fingerprint,torch
from fairlead_cell import PARAMS,Decide

ROOT="v2fairlead28"
DECK="eca994506e058f8b7913cd635d60b0d4f657c215611757ca747ce0c8fde76bea"
ALT=("1f2b71b7341f1ff113989884e9c970d25098d60e745999339a6f48e4e55b4aca",
     "364cfd818112b743284685762052ca4aca2d3d885e271e1204763bbf2ba6ecac",
     "2c5b0f5e92a1923f6f0480df684a7fb02bf190a8ee81dcc37156070f590525ce")


def code():
    return dict(trunk=pin(tr.code()),old=pin(source.code()),cell=sha(Path(cell.__file__)),
               cases=sha(Path(tasks.__file__)),fit=sha(Path(__file__)))


def place(h,i,arm=""):
    assert i in (1,2,3)and arm in ("",*ARMS)and h.is_dir()and h.resolve()==h
    d=h/ROOT/str(i)/arm
    assert d==d.resolve()and not any((p/".git").exists()for p in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def guard(h,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(h).free>17*2**30
    assert sum(p.stat().st_size for p in (h/ROOT).rglob("*")if p.is_file())<2**31


class Floor:
    def __init__(self,h,out,i):
        d=tr.place(h,i)
        q,=[r for r in tr.rows("runs","trimtab")if r["seed"]==i]
        x,y=(read(d/(k+".json"))for k in ("exam","repeat"))
        assert x["proof"]==y["proof"]and x["stamp"]==pin(x["proof"])==y["stamp"]==q["exam"]
        assert sha(d/"repeat.json")==q["repeat"]
        cfg=x["proof"]["cfg"]
        assert cfg["code"]==tr.code()
        stack,head,_,stats=tr.old.source(h,out,i)
        assert all(cfg[k]==v for k,v in stats.items())
        adjusted,_,fit=tr.study.load(h,i,"keep",stack[0])
        assert cfg["course"]==pin(fit["cfg"])and cfg["adjusted"]==fingerprint(adjusted.state_dict())
        choices={a:tr.train.load(h,i,a)[0]for a in tr.train.ARMS}
        assert cfg["gates"]==fingerprint({a:q.state_dict()for a,q in choices.items()})
        self.initial,self.layer,self.surface,self.reader,_=stack
        self.engine=tr.systems(stack,choices,adjusted)[1][1]
        self.f=adjusted
        self.head=head
        self.mark=dict(author=cfg["source"],exam=q["exam"],material=fit["mark"]["file"],
                       weights=self.digest(),encoder=fingerprint(self.layer.state_dict()),echo=cfg["echo"])

    def digest(self):
        return fingerprint((self.initial.state_dict(),self.layer.state_dict(),self.reader.state_dict(),
            self.f.state_dict(),self.head.state_dict(),self.engine.charge.state_dict(),self.engine.terms))

    def empty(self,n):
        bank=self.f.initial(n)
        return bank,tr.old.src.cell.inherited.empty(bank),bank.new_zeros(n,64,64)

    def contact(self,current,seen):
        bank,subject,reg=current
        row,updated,_=self.engine.step(self.f,self.layer,self.reader,bank,seen,subject,reg,"weight")
        return (row[0],row[3],updated),row

    def deposit(self,text):
        state=self.empty(len(text))
        before=[state[0]]
        for k in range(max(map(len,text))):
            mask=torch.tensor([k<len(x)for x in text])
            seen=self.surface.lines([x[k]if k<len(x)else "pad"for x in text])
            now,_=self.contact(state,seen)
            state=tuple(torch.where(mask.view(-1,*([1]*(v.ndim-1))),u,v)for u,v in zip(now,state,strict=True))
            before.append(state[0])
        return before


def pack(floor,lines,y,sites,memory):
    seen=floor.surface.lines(lines)
    obs=cell.observe(floor.layer,seen,memory)
    wanted=[label(x,k)for x,k in zip(lines,y,strict=True)]
    assert len(lines)==32 and obs[0].shape[:2]==seen[2].shape
    return obs,torch.tensor(y),torch.tensor(wanted),torch.tensor(sites)


@torch.no_grad()
def packets(h,i,floor,t):
    a,b,c=learning(i)
    assert pin(a)==source.COURSE[i-1]and pin(b)==source.KEYS[i-1]and pin(c)==ALT[i-1]
    material=[]
    for idx,(base,alter) in enumerate(zip(a,c,strict=True)):
        accounts=[r[0]for r in base]
        history=floor.deposit(accounts)
        memory=history[-1].repeat_interleave(4,0)
        for k,(lines,_,_,r)in enumerate(base):
            if r[2][0]in lines:memory[k*4+2]=history[lines.index(r[2][0])][k]
        def one(ex):
            lines,y,sites=zip(*(v for r in ex for v in r[-1]),strict=True)
            return pack(floor,lines,y,sites,memory)
        u,v=one(base),one(alter)
        assert torch.equal(u[0][2],v[0][2])and torch.equal(u[1],v[1])
        assert torch.equal(u[2],torch.tensor(b[idx]))
        material.append((u,v))
        if not idx%20:guard(h,t)
    assert floor.digest()==floor.mark["weights"]
    order=stream(i)
    assert len(order)==STEPS and all(sorted(order[k:k+128])==list(range(128))for k in range(0,STEPS,128))
    return material,dict(course=pin(a),other=pin(c),source=floor.mark,data=fingerprint(material),
               order=pin(order),pieces=sum(int(p[0][0][2].sum())for p in material)*8)


def fit(h,i,phase,arm,material,info,t):
    assert phase in ("pre","fit")
    d=place(h,i,arm)
    dest=d/(phase+".json")
    pre=phase=="pre"
    ident=194983+i*557
    torch.manual_seed(ident)
    net=Decide().train()
    cfg=dict(seed=i,init=ident,arm=arm,steps=STEPS,n=PARAMS,lr=.004,engine=str(torch.__version__),
              deck=DECK,code=code(),start=fingerprint(net.state_dict()),**info)
    earlier=read(source.place(h,i,"bound")/"fit.json")["cfg"]
    assert earlier["init"]==ident and earlier["course"]==info["course"]
    inherited=net.state_dict()
    for k in ("at.weight","at.bias"):del inherited[k]
    assert fingerprint(inherited)==earlier["start"]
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
        rev=int(arm=="across"and ((j-1)//128)%2)
        opt.zero_grad(set_to_none=True)
        loss,row=cell.lesson(net,material[k][rev])
        assert loss.isfinite()
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,foreach=False,error_if_nonfinite=True)
        opt.step()
        row.update(step=j,batch=k,mirror=rev,norm=round(float(norm)*1.e6))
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
    print("FAIRLEAD",i,arm,j,trace[-1]["model"][:12],trace[-1]["yes"],round(elapsed,2),flush=True)


def load(h,i,a):
    d=place(h,i,a)
    x,y=(read(d/(k+".json"))for k in ("pre","fit"))
    cfg=x["cfg"]
    assert cfg==y["cfg"]and cfg["seed"]==i and cfg["arm"]==a
    assert cfg["code"]==code()and cfg["n"]==PARAMS and cfg["deck"]==DECK
    assert cfg["course"]==source.COURSE[i-1]and cfg["other"]==ALT[i-1]
    assert cfg["order"]==pin(stream(i))and cfg["engine"]==str(torch.__version__)
    assert x["rows"]==y["rows"][:110]and len(x["rows"])==110 and len(y["rows"])==STEPS and y["replay"]==10
    for r,k in ((x,100),(y,STEPS)):
        obj=checkpoint(d,k,cfg,r["mark"])
        assert obj["log"]==pin(r["rows"][:k])and fingerprint(obj["net"])==r["rows"][k-1]["model"]
    net=Decide()
    net.load_state_dict(obj["net"],strict=True)
    return net.eval().requires_grad_(False),y


def setup():
    tr.pa.fit.setup()
    assert tasks.seal()==DECK and sys.flags.isolated and not sys.flags.optimize


def phase(h,out,i,mode):
    t=time.monotonic()
    place(h,i)
    guard(h,t)
    floor=Floor(h,out,i)
    material,info=packets(h,i,floor,t)
    for a in ARMS:fit(h,i,mode,a,material,info,t)
    if mode=="fit":
        first,second=[load(h,i,a)[1]for a in ARMS]
        assert first["rows"][:128]==second["rows"][:128]
        assert sum(int(r["mirror"])for r in second["rows"])==512
        print("First 128 updates identical, exact ten-step restarts,",info["pieces"],"word contacts",flush=True)
    guard(h,t)


if __name__=="__main__":
    setup()
    for v in sys.argv[4:]:phase(Path(sys.argv[1]),Path(sys.argv[2]),int(v),sys.argv[3])
