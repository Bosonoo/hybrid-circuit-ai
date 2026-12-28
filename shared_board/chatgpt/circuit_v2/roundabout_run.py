"""ROUNDABOUT. Compare possible starts using read-only projections from one common bank."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import roundabout_cases as c
import viaductr_measure as base
from viaductr_measure import lab,load_base,load,torch,pin,read,save,fingerprint,sha,studio
from loom_counts import rows
F=lab.F
ROOT="v2roundabout28"
DECK="dd9a321fee377d84c324dbb8754ef53060b0e29a2731d57c38da150f543366e7"


def place(home,i):
    d=home/ROOT/str(i)
    assert d==d.resolve()and home.is_dir()and i in (1,2,3)
    assert not any((v/".git").exists()for v in (d,*d.parents))
    d.mkdir(exist_ok=True,parents=True)
    return d


def guard(home,t):
    assert time.monotonic()-t<1800 and shutil.disk_usage(home).free>17*2**30
    assert sum(p.stat().st_size for p in (home/ROOT).rglob("*")if p.is_file())<512*2**20


def code():
    return dict(lineage=pin(base.sources()),runner=sha(Path(__file__)),deck=sha(Path(c.__file__)))


def compare(bank,menu,goal,mode):
    # Neither budget nor true trajectory length enters this operation.
    # Batch x two offered addresses x three separate goal queries.
    assert mode in c.ARMS and menu.size(1)==2 and goal.size(1)==3
    q=menu
    if mode=="borrow":bank=bank[torch.arange(len(bank))^1]
    alive=torch.ones(q.shape[:2],dtype=torch.bool)
    scores=[];decisions=[];moments=[];amplitudes=[]
    for step in range(6):
        h=lab.single(q,bank)[:,:,:64]
        rms=h.square().mean(2).sqrt()
        alive=alive&(rms>=.55)
        nxt=F.normalize(h if mode=="linear"else (3.*h).tanh(),dim=2,eps=1.e-4)
        # Keep scoring based on the two actual candidates before intervention.
        value=(nxt@goal.transpose(1,2)).masked_fill(~alive[:,:,None],-2.)
        assert value.isfinite().all()
        scores.append(value);amplitudes.append(rms)
        score,idx=torch.stack(scores,1).max(1)
        best,second=score.sort(1,descending=True)
        active=(best[:,0]>=.7)&(best[:,0]-best[:,1]>=.1)
        out=torch.where(active,second[:,0]+1,0)
        elapsed=1+idx.gather(1,second[:,:1]).squeeze(1)
        moments.append(torch.where(active,elapsed,0))
        decisions.append(out)
        q=menu if mode=="hold"else nxt.flip(1)if mode=="mixup"else nxt
    return torch.stack(decisions,2),torch.stack(moments,2),fingerprint((torch.stack(scores),torch.stack(amplitudes)))


def check_old(home,i,kind,floor,s):
    view=base.history(floor,s)
    original=base.path(home,i)/(kind+"_panel")
    x=read(original/"exam.json")
    assert x["mark"]==pin(x["proof"])and x["proof"]["earlier"]==view
    ref=next(v for v in rows("runs","viaductr")if v["seed"]==i and v["arm"]==kind)
    assert x["mark"]==ref["exam"]and x["proof"]["model"]==ref["model"]==fingerprint(floor.state_dict())
    return dict(parent=ref["exam"],old=pin(view),
                previous=sum(all(a+b)for a,b in view["bits"]),model=ref["model"])


@torch.no_grad()
def run(home,i,phase):
    t=time.monotonic()
    assert phase in ("exam","repeat")and c.seal()==DECK
    d=place(home,i)
    dst=d/(phase+".json")
    reverse=phase=="repeat"
    def order(v):return v[::-1]if reverse else v
    cfg=dict(seed=i,deck=DECK,code=code(),engine=str(torch.__version__),writer=studio.evidence(i,"mixed")["model"])
    if dst.exists():
        x=read(dst)
        assert x["proof"]["cfg"]==cfg and x["stamp"]==pin(x["proof"])
        if reverse:assert x["proof"]==read(d/"exam.json")["proof"]
        return
    guard(home,t)
    original,s=load_base(home,i)
    data={};summaries={};timing={}
    for kind in order(("before","keep")):
        layer=original if kind=="before"else load(home,i,kind,original)[0]
        info=check_old(home,i,kind,layer,s)
        for style,depth in order(c.tests()):
            group=c.block(style,depth)
            # Fact-only messages. The readout supplies no suggestion to the deposit.
            text=[(facts,None)for facts,_,_ in group]
            tag="sits"if style=="sits"else"in"
            bank=base.deposit(s,layer,text,tag)
            stamp=fingerprint(bank)
            menu=lab.code(s,[m for _,m,g in group])[:,:,:64]/8.
            goals=lab.code(s,[g for _,m,g in group])[:,:,:64]/8.
            assert all(torch.allclose(x.norm(dim=2),torch.ones(x.shape[:2]))for x in (menu,goals))
            results={}
            for a in order(c.ARMS):
                tape={}
                for r in order((0,1)):
                    current=menu.flip(1)if r else menu
                    now=time.perf_counter_ns()
                    outcome,when,sig=compare(bank,current,goals,a)
                    us=(time.perf_counter_ns()-now)//1000
                    timing.setdefault(kind+"_"+a,[]).append(us)
                    tape[str(r)]=dict(path=sig,decision=outcome.tolist(),turn=when.tolist())
                results[a]=tape
                assert stamp==fingerprint(bank)and info["model"]==fingerprint(layer.state_dict())
            data[f"{kind}_{style}_{depth}"]=dict(bank=stamp,proposals=fingerprint((menu,goals)),trial=results)
            guard(home,t)
        summaries[kind]=info
        print("ROUNDABOUT",i,phase,kind,round(time.monotonic()-t,2),flush=True)
    proof=dict(cfg=cfg,data=data,base=summaries)
    if reverse:assert proof==read(d/"exam.json")["proof"]
    guard(home,t)
    save(dst,dict(proof=proof,stamp=pin(proof),timing=timing,seconds=time.monotonic()-t))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for tag in sys.argv[3:]:run(Path(sys.argv[1]),int(tag),sys.argv[2])
