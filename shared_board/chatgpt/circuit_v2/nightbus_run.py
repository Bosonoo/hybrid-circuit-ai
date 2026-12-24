"""NIGHTBUS. No teacher or true stop on the action path. Fixed synthetic inputs only."""
import sys,time,shutil
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import grover_run as g
from grover_run import torch,c
import test_nightbus_public as p


def place(home,i,a):
    assert i in (1,2,3)and a in c.MODES
    return home/f"v2nightbus{i}"/a


def thin(state,mask):
    if mask is None:return state
    if torch.is_tensor(state):return state*mask
    # Group the two integrated values first, then the two delayed inputs.
    x,y=state
    u,v,r,s=mask.chunk(4)
    return ((x[0]*u,x[1]*r),(y[0]*v,y[1]*s))


def play(net,gru,mode):
    mask=None
    if mode in p.ARMS[3:]:
        mask=torch.ones(64 if gru else 128)
        mask[p.halves(gru,mode)]=0
    start,services=p.trips()
    here=1+torch.tensor(start)
    asks=torch.full_like(here,47)
    state=None
    out=[]
    for index,command in enumerate(services):
        service=torch.tensor(command)+24
        if mode=="list":
            presented=torch.stack((here,service),-1)if not index else service[:,None]
            _,state=net(presented,state)
            z,_=net(asks[:,None],state)
        else:
            seq=(service,asks)if index and mode=="unheard"else (here,service,asks)
            if index:state=thin(state,mask)
            z,state=net(torch.stack(seq,-1),state)
        assert z.shape==(p.SIZE,23)and torch.isfinite(z).all()
        values=z.double().topk(2,-1).values
        choice=z.argmax(-1)
        flag=(values[:,0]-values[:,1]<=1.e-6).long()
        out.append(dict(leg=index+1,stations=p.encode(choice.tolist()),tie=p.encode(flag.tolist())))
        here=choice+1
    return out


@torch.no_grad()
def run(h,phase,i,a):
    start=time.monotonic()
    assert shutil.disk_usage(h).free>17*2**30 and all(not(q/".git").exists()for q in (h,*h.parents))
    d=place(h,i,a)
    d.mkdir(parents=True,exist_ok=True)
    dest=d/f"{phase}.json"
    code={k:g.sha(Path(__file__).with_name(k+".py"))for k in ("nightbus_run","test_nightbus_public")}
    if dest.exists():
        assert g.read(dest)["proof"]["code"]==code
        return
    folder=g.site(h,i,a)
    cfg,net,opt,xs,ys=g.make(i,a)
    fit=g.read(folder/"fit.json")
    check=g.read(folder/"check.json")
    assert fit["config"]==check["config"]==cfg and check["original"]==g.sha(folder/"fit.json")
    assert check["replay"]==c.seal(fit["tape"])and len(fit["tape"])==10
    snap=g.restore(folder,cfg,net,opt,c.TOTAL)
    assert snap["curve"]==fit["curve"]
    assert g.same(net,xs,ys,c.TOTAL,fit["curve"][-1])
    assert g.assess(net,xs[2],ys[2],"reserved")==check["exam"]
    stages={}
    for mode in (p.ARMS if phase=="exam"else reversed(p.ARMS)):
        stages[mode]=play(net,cfg["model"]=="gru",mode)
    ends={}
    for k in p.ARMS:
        counted=p.compute(stages[k],{},k,check["exam"]["reserved_answers"].replace(".",""))
        ends[k]=[[q["right"],q["chain"]]for q in counted if q["leg"]in (2,8,16)]
    proof=dict(seed=i,arm=a,base=g.sha(folder/"check.json"),routes=c.seal(p.trips()),code=code,
               last=g.digest(net.state_dict()),choices=stages,counts=ends)
    assert proof["last"]==fit["curve"][-1]["model"]
    if phase=="repeat":assert proof==g.read(d/"exam.json")["proof"]
    elapsed=time.monotonic()-start
    g.save(dest,dict(proof=proof,seconds=elapsed))
    print("NIGHTBUS",i,a,phase,round(elapsed,2),ends["self"],ends["list"],ends["reset"],flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize and sys.argv[2]in ("exam","repeat")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for arg in sys.argv[3:]:
        i,a=arg.split("/")
        run(Path(sys.argv[1]),sys.argv[2],int(i),a)
