"""STOWAGER. Compare possible starts using read-only projections from one common bank."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import roundabout_cases as c
import viaductr_measure as base
from viaductr_measure import lab,load_base,load,torch,pin,read,save,fingerprint,sha,studio
import roundabout_run as parent
from roundabout_run import compare,check_old
import stowage_run as store
DIRECTIONS=("advance","source","target","register","scramble")
F=lab.F
ROOT="v2stowager28"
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
    return dict(prior=pin(parent.code()),rule=pin(store.code()),run=sha(Path(__file__)))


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
    prior=parent.place(home,i)
    x,y=(read(prior/(p+".json"))for p in ("exam","repeat"))
    assert x["proof"]==y["proof"]and pin(x["proof"])==x["stamp"]==y["stamp"]
    layer=load(home,i,"keep",original)[0]
    first=check_old(home,i,"keep",layer,s)
    assert x["proof"]["base"]["keep"]==first
    for kind in order(DIRECTIONS):
        old=store.retention(layer,s,kind)
        info=dict(**first,older=old["proof"],real=old["total"],ref=x["stamp"],
                  extra=4096*int(kind in ("register","scramble")))
        for style,depth in order(c.tests()):
            group=c.block(style,depth)
            # Fact-only messages. The readout supplies no suggestion to the deposit.
            text=[(facts,None)for facts,_,_ in group]
            tag="sits"if style=="sits"else"in"
            now=time.perf_counter_ns()
            working=store.allocate(layer,len(text),kind)
            for line in zip(*(c.describe(style,pairs)for pairs,_ in text),strict=True):
                working=store.write(layer,working,s.lines(line),kind)
            timing.setdefault(kind+"_deposit",[]).append((time.perf_counter_ns()-now)//1000)
            bank=working[0]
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
            if kind=="advance":assert data[f"{kind}_{style}_{depth}"]==x["proof"]["data"][f"keep_{style}_{depth}"]
            guard(home,t)
        summaries[kind]=info
        print("STOWAGER",i,phase,kind,round(time.monotonic()-t,2),flush=True)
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
