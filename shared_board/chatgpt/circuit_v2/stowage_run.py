"""STOWAGE. Different directions on the same four residual writes. Never supply a query to a write."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import stowage_cases as c
import waystation_run as prev
from waystation_run import (torch,lab,base,load_base,load,fingerprint,save,pin,read,studio,sha,check_old,
                             decide,assess,audit,bits)
ROOT="v2stowage28"
DECK="307ca0df4788ac4d7ed528edf7654d89c4bcbd18591af86e6eeea3c9f6b6ab96"


def code():
    return dict(previous=pin(prev.code()),run=sha(Path(__file__)),cases=sha(Path(c.__file__)))


def allocate(layer,n,a):
    x=layer.initial(n)
    return (x,x.new_zeros(n,64,64)if a in ("register","scramble")else x.new_empty(n,0))


def heading(x,memory,extra,a):
    if a=="advance":return x
    front=memory[:,:,:64]/8.
    if a=="source":metric=front@front.transpose(1,2)
    elif a=="target":metric=front.transpose(1,2)@front
    elif a=="blank":metric=torch.zeros_like(front)
    elif a=="scramble":metric=extra.roll((17,17),(1,2))
    elif a=="register":metric=extra
    else:raise ValueError(a)
    z=torch.linalg.solve(torch.eye(64)+4.*metric,x.transpose(1,2)).transpose(1,2)
    z=z/(z*x).sum(2,True).clamp_min(.125)
    if a=="blank":assert torch.equal(z,x)
    return z*(2./z.norm(dim=2,keepdim=True).clamp_min(2.))


def write(layer,state,text,a):
    m,extra=state
    x,prob,*_=layer.activity(text)
    mass=prob.sum(-1,True)
    value=prob@text[1]
    change=heading(x,m,extra,a)
    assert change.isfinite().all()and change.norm(dim=2).amax()<2.00001
    for _ in range(4):
        m=(m+.5*(change.transpose(1,2)@(value-(x@m)*mass))).clamp(-1.,1.)
    if extra.numel():extra=extra+x.transpose(1,2)@(mass*x)
    return m,extra


def fill(layer,surface,group,a,prior=None):
    messages=[c.c.source.text(k,"in")for k,_ in group]
    state=allocate(layer,len(group),a)if prior is None else prior
    for h in zip(*messages,strict=True):
        state=write(layer,state,surface.lines(h),a)
    return state


def retention(layer,surf,a):
    tests=base.c.retained()
    prompts=surf.lines([x for x,v in tests])
    m,_=write(layer,allocate(layer,len(tests),a),prompts,a)
    start=lab.code(surf,[[t[0]for t in pair]for _,pair in tests])[:,:,:64]/8.
    words=[w for _,pair in tests for v in pair for w in v[1:]]
    gold=surf.desired(words).view(len(tests),2,2,6)
    first=lab.single(start,m)
    second=lab.single(lab.F.normalize(first[:,:,:64],dim=-1,eps=1.e-4),m)
    data=torch.stack([lab.decode(layer,v)for v in (first,second)],2)
    hits=lab.success(data,gold)
    return dict(total=int(hits.all(2).all(1).sum()),proof=fingerprint((data,m,hits)))


def place(home,i):
    d=home/ROOT/str(i)
    assert d==d.resolve()and home.is_dir()and i in (1,2,3)
    assert not any((v/".git").exists()for v in (d,*d.parents))
    d.mkdir(exist_ok=True,parents=True)
    return d


def guard(home,t):
    assert time.monotonic()-t<1800 and shutil.disk_usage(home).free>17*2**30
    assert sum(p.stat().st_size for p in (home/ROOT).rglob("*")if p.is_file())<512*2**20



def examine(state,menu,goals,layer,s,group,order):
    bank=state[0]
    stamp=fingerprint(state)
    tape={}
    for r in order((0,1)):
        first=menu.flip(1)if r else menu
        pick,at,signal,amp,vec=decide(bank,first,goals,"advance",layer,s.key)
        tape[str(r)]=dict(choices=pick.tolist(),times=at.tolist(),path=signal)
        if not r:live=amp,vec
    actual=c.c.paths
    g,u,z=assess(bank,[actual(e,m)for e,m,_ in group],s)
    tape["audit"]=audit(*live,g)
    assert fingerprint(state)==stamp
    return dict(bank=fingerprint(bank),state=stamp,extra=state[1].numel()//len(bank),
                individual=bits((u>=.55)&(z>=.7)),direct=fingerprint((g,u,z)),read=tape)


@torch.no_grad()
def run(h,i,phase):
    start=time.monotonic()
    d=place(h,i)
    rev=phase=="repeat"
    assert c.seal()==DECK and phase in ("exam","repeat")
    def order(g):return g[::-1]if rev else g
    src=read(prev.place(h,i)/"exam.json")
    assert pin(src["proof"])==src["stamp"]and src["proof"]==read(prev.place(h,i)/"repeat.json")["proof"]
    cfg=dict(seed=i,deck=DECK,files=code(),writer=studio.evidence(i,"mixed")["model"],engine=str(torch.__version__),ref=src["stamp"])
    dst=d/(phase+".json")
    if dst.exists():
        x=read(dst)
        assert x["proof"]["cfg"]==cfg and x["stamp"]==pin(x["proof"])
        if rev:assert x["proof"]==read(d/"exam.json")["proof"]
        return
    guard(h,start)
    orig,s=load_base(h,i)
    f=load(h,i,"keep",orig)[0]
    known=check_old(h,i,"keep",f,s)
    assert known==src["proof"]["source"]
    data={};cost={a:[]for a in c.ARMS}
    old={a:retention(f,s,a)for a in order(c.ARMS)}
    for v,d0,k in order(c.TESTS):
        tag=f"{v}_{d0}_{k}"
        group=c.c.block(v,d0,k)
        menu=lab.code(s,[a for _,a,_ in group])[:,:,:64]/8.
        goals=lab.code(s,[a for _,_,a in group])[:,:,:64]/8.
        out={}
        for a in order(c.ARMS):
            t=time.perf_counter_ns()
            state=fill(f,s,[(e,None)for e,_,_ in group],a)
            cost[a].append((time.perf_counter_ns()-t)//1000)
            stamp=fingerprint(state)
            g=examine(state,menu,goals,f,s,group,order)
            if a in ("advance","blank"):
                p=src["proof"]["results"][tag]
                assert all(g[r]==p[r]for r in ("bank","individual","direct"))and g["read"]==p["read"]["advance"]
            rec=dict(initial=g)
            if (d0,k)==(6,24):
                earlier,later=c.notify(v)
                unchanged=fill(f,s,earlier,a,state)
                fresh=fill(f,s,later,a,state)
                restored=fill(f,s,earlier,a,fresh)
                for opt in order(c.PANELS):
                    q={"repeat":unchanged,"opposite":fresh,"return":restored}[opt]
                    aligned=group if opt!="opposite"else [group[n^1]for n in range(len(group))]
                    rec[opt]=examine(q,menu,goals,f,s,aligned,order)
            out[a]=rec
            assert fingerprint(state)==stamp and fingerprint(f.state_dict())==known["model"]
        data[tag]=out
        guard(h,start)
    proof=dict(cfg=cfg,source=known,results=data,old=old)
    if rev:assert proof==read(d/"exam.json")["proof"]
    save(dst,dict(proof=proof,stamp=pin(proof),timing=cost,seconds=time.monotonic()-start))
    print("STOWAGE",i,phase,round(time.monotonic()-start,2),pin(proof)[:16],flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    for tag in sys.argv[3:]:run(Path(sys.argv[1]),int(tag),sys.argv[2])
