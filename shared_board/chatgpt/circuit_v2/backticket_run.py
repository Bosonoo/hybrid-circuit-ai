"""BACKTICKET. Does the live state distinguish the origins of converging journeys?"""
import sys,hashlib,shutil,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import returntrip_run as t
from returntrip_run import c,r,g,torch
import test_backticket_public as s


def path(home,i,f,a):
    assert i in (1,2,3)and f in s.u.p.FAMILIES and a in s.u.ARMS
    return home/f"v2backticket{i}"/f/a


def load(home,i,f,a):
    model,opt,x,y,cfg,base=t.starting(home,i,f,a)
    d=t.location(home,i,f,a)
    earlier=g.read(d/"repeat.json")
    assert earlier["config"]==cfg
    prior=earlier["proof"]
    assert prior==g.read(d/"exam.json")["proof"]
    if a!="fixed":
        assert r.resume(d,cfg,model,opt,s.u.p.STEPS)==g.read(d/"fit.json")["rows"]
    assert g.digest(model.state_dict())==prior["last"]
    model.eval().requires_grad_(False)
    assert [g.assess(model,u,v,"hits")for u,v in zip(x,y,strict=True)]==prior["ordinary"]
    docs={k:g.sha(Path(__file__).with_name(k+".py"))for k in (*t.NAMES,"returntrip_run","test_backticket_public","backticket_run")}
    assert all(docs[k]==v for k,v in cfg["code"].items())
    return model,dict(seed=i,learner=f,arm=a,tasks=c.seal(s.histories()),base=prior["last"],
                      source=g.sha(d/"repeat.json"),programs=docs,l2=.01)


def read(z):
    """One ridge read on fresh shared suffixes. Never an input to the learned traveller."""
    fit,test=z.double().chunk(2)
    avg=fit.mean(0)
    a=fit-avg
    eye=torch.eye(z.size(1),dtype=torch.float64)
    code=torch.eye(23,dtype=torch.float64).repeat(s.GROUPS,1)
    w=torch.linalg.solve(a.T@a+.01*eye,a.T@code)
    out=(test-avg)@w
    guesses=r.selected(out)[1]
    return guesses.tolist(),g.digest((w,avg,out))


def classes(a):
    raw=a.contiguous().numpy()
    for j in range(s.GROUPS):
        v=[x.tobytes() for x in raw[23*j:23*(j+1)]]
        found,hashed={},{}
        ids=[found.setdefault(data,k)for k,data in enumerate(v)]
        checked=[hashed.setdefault(hashlib.sha256(data).digest(),k)for k,data in enumerate(v)]
        assert ids==checked
        yield ids


@torch.no_grad()
def test(model,mode):
    earlier,final=s.histories()
    groups=earlier+final
    total=2*s.CASES
    code=model.body.embedding
    here=code(torch.arange(1,24).repeat(len(groups)))
    q=code(torch.full((total,),47))
    first=torch.zeros(s.CASES,dtype=torch.long)
    state=None
    traces=[]
    rows=[]
    known={}
    for j in range(1,33):
        if j==1:
            service=torch.tensor([x for x,y,z in groups]).flatten()
        else:
            service=torch.tensor([y[j-2]for x,y,z in groups]).repeat_interleave(23)
        order=code(service+24)
        _,state,_=model.step(here,state)
        _,state,_=model.step(order,state)
        z,state,_=model.step(q,state)
        here=model.response(z,mode)
        chosen=r.selected(z[s.CASES:])[1]
        wanted=torch.tensor([ans[j-1]for _,_,ans in final]).repeat_interleave(23)
        first=torch.where(first.eq(0)&chosen.ne(wanted),j,first)
        if j not in s.LEVELS:continue
        v=[state[0]]if model.gru else [u for layer in state for u in layer]
        matrix=torch.cat((*v,here),1)
        assert matrix.shape==(total,96 if model.gru else 160)
        assert matrix.dtype==torch.float32 and torch.isfinite(matrix).all()
        labels,digest=read(matrix)
        traces.append(dict(leg=j,state=matrix.size(1),proof=g.digest(matrix),probe=digest))
        for group,ids in enumerate(classes(matrix[s.CASES:])):
            if group in known:assert s.agree(known[group],ids)
            known[group]=ids
            sl=slice(group*23,(group+1)*23)
            rows.append(dict(leg=j,group=group,identity=c.code(ids),guesses=c.code(labels[sl]),
                       out=c.code(chosen[sl].tolist()),faults=".".join(map(str,first[sl].tolist()))))
    return dict(origins=rows,traces=traces,result=s.audit(rows,{}))


def run(h,i,f,a,phase):
    assert phase in ("exam","repeat")
    assert shutil.disk_usage(h).free>17*2**30 and not any((v/".git").exists()for v in (h,*h.parents))
    start=time.monotonic()
    d=path(h,i,f,a)
    d.mkdir(parents=True,exist_ok=True)
    model,cfg=load(h,i,f,a)
    dest=d/(phase+".json")
    if dest.is_file():
        assert g.read(dest)["config"]==cfg
        return
    modes=s.TYPES if phase=="exam"else reversed(s.TYPES)
    out={name:test(model,name)for name in modes}
    assert cfg["base"]==g.digest(model.state_dict())
    if phase=="repeat":
        older=g.read(d/"exam.json")
        assert older["config"]==cfg and older["proof"]==out
    seconds=time.monotonic()-start
    g.save(dest,dict(config=cfg,proof=out,seconds=seconds))
    print("BACKTICKET",i,f,a,phase,round(seconds,2),
          [(k,v["result"][-1]["through"],v["result"][-1]["bound"],v["result"][-1]["probe"])for k,v in out.items()],flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for item in sys.argv[3:]:
        i,f,a=item.split("/")
        run(Path(sys.argv[1]),int(i),f,a,sys.argv[2])
