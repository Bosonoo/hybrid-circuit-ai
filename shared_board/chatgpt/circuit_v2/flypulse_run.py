"""FLYPULSE. Frozen, paired current interventions. No fitted or deployed policy changes."""
from pathlib import Path
import time,sys,json,random
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flyswap_run as r
from flyswap_run import c,lib,seal

ARMS=("local","scramble","broad","cut","slots")
PANELS=("transfer","six","long")
WINDOWS=("start","first","second","third","following","idea")
MODES=("base","avh","avr","avboth","sendh","sendr","sendboth")


def decks():
    rng=random.Random(491033)
    fam=c.plans(False)
    held=c.plans(True)
    rng.shuffle(fam)
    rng.shuffle(held)
    _,stored=c.pools()
    assert held[:128]==stored["transfer"]
    rng=random.Random(975931)
    extra=[]
    for a,b in held[128:192]:
        prefix=tuple(rng.randrange(15)+15*int(rng.randrange(3)==0) for _ in range(21))
        extra.append((prefix+a,prefix+b))
    assert len(extra)==64
    return dict(transfer=stored["transfer"],six=stored["six"],long=extra)


def stream(n):
    pairs=decks()[n]
    x,y,e=c.streams(list(range(6))*len(pairs)*2,
                    [plan for pair in pairs for plan in pair for _ in range(6)])
    assert torch.equal(x[4:],x[4:,::6].repeat_interleave(6,1))
    u=y[-1].view(-1,2,6)
    assert ((u[:,0]!=u[:,1]).sum(1)==3).all()
    assert (u.sort(-1).values==torch.arange(6)).all()
    return x,y,e


def path(root,i,a):
    assert a in ARMS and i in (1,2,3)
    return root/f"v2flypulse{i}"/a


def code():
    return {**r.codes(),"pulse":seal(Path(__file__).read_bytes())}


def parent(root,i,a):
    d=r.site(root,i,a)
    left,right=[json.loads((d/(s+".json")).read_bytes())["proof"] for s in ("fit","replay")]
    assert left==right and left["scripts"]==r.codes()
    assert left["seed"]==i and left["arm"]==a
    file=d/"final.pt"
    assert seal(file.read_bytes())==left["last"]
    m=r.cell.make(a,i)
    m.load_state_dict(torch.load(file,map_location="cpu",weights_only=True))
    assert lib.digest(m)==left["endpoint"]
    return m.eval(),left


def drives(net,x,old):
    # Extract from the true recurrent trajectory, before each update.
    prev=torch.cat([torch.zeros_like(old[:1]),old[:-1]])
    h=prev[:,:,-1:]
    compact=net.arm=="slots"
    if compact:
        z=prev[:,:,:6].mean(-1,keepdim=True).expand(-1,-1,6)
    else:
        mat=net.back
        if net.arm=="cut":mat=torch.zeros_like(mat)
        if net.arm=="broad":mat=torch.full_like(mat,1/30)
        if net.arm=="scramble":mat=mat[:,net.perm]
        z=torch.stack([v@mat.T for v in prev[:,:,18:48].unbind()])
    first,who,mode=x.split([6,6,4],-1)
    pair=torch.stack([first,who],-1)
    if not compact:pair=pair.repeat_interleave(3,2)
    q=torch.cat([pair,mode[:,:,None].expand(-1,-1,z.shape[2],-1)],-1)
    return z,h,q


def replay(net,x,z,h,q):
    p=torch.zeros_like(z[0])
    xs=[]
    for j in range(len(x)):
        p=net.p(p,z[j],h[j],q[j])
        xs.append(p)
    y=torch.stack(xs)
    if net.arm=="slots":
        return 12*y,y
    return 12*y.view(len(x),x.shape[1],6,3).mean(-1),y


def intervention(mask,u,v):
    return torch.where(mask[:,:,None],v,u)


def average(v):
    return v.view(len(v),-1,6,v.size(-1)).mean(2).repeat_interleave(6,1)


def fixedness(logits):
    items=logits.reshape(-1,6,6)
    # For recipient d, compare the five openings other than d.
    pos=torch.eye(6,dtype=torch.bool)
    highs=items.masked_fill(pos,-torch.inf).amax(1)
    lows=items.masked_fill(pos,torch.inf).amin(1)
    return float((highs-lows).amax())


def plan(x,z,h,order,n):
    me=average(z)
    mh=average(h)
    yield "base",z,h
    yield "avh",z,mh
    yield "avr",me,h
    yield "avboth",me,mh
    moved=z[:,order]
    sent=h[:,order]
    yield "sendh",z,sent
    yield "sendr",moved,h
    yield "sendboth",moved,sent
    if n!="transfer":return
    j=torch.arange(len(x))[:,None]
    real=x[:,:,13].bool()
    for k in range(3):
        yield WINDOWS[k+1],z,intervention(real&(j%4==k),h,mh)
    yield "start",z,intervention((j<4).expand(-1,len(order)),h,mh)
    yield "following",z,intervention(real.roll(1,0)&(j%4==3),h,mh)
    yield "idea",z,intervention(x[::4,:,14].bool().repeat_interleave(4,0),h,mh)


def score(y):
    top=y.topk(2,dim=-1).values
    unique=top[:,0]-top[:,1]>1.e-6
    return "".join("abcdefx"[k] for k in torch.where(unique,y.argmax(1),-1).tolist())


@torch.no_grad()
def check(net,old,n,again):
    x,y,end=stream(n)
    logits,s=net.flow(x)
    if n!="long":
        a=old["trials"][n]
        assert seal(x,y)==a["tag"] and seal(s)==a["state"]
        assert seal(logits)==a["arms"]["normal"]["hash"]
    z,h,q=drives(net,x,s)
    change=torch.arange(x.shape[1]).view(-1,6).roll(3,1).flatten()
    out={}
    runs=list(plan(x,z,h,change,n))
    for name,b,d in (reversed(runs) if again else runs):
        raw,p=replay(net,x,b,d,q)
        assert torch.isfinite(raw).all()
        if name=="base":
            assert torch.equal(raw,logits)
            assert torch.equal(p,s[:,:,:p.shape[-1]])
        free=fixedness(raw[-1])
        if name=="avboth":assert free<=1e-5
        out[name]=dict(answers=score(raw[-1]),logits=seal(raw),signal=seal(b,d),offdiag=free,
                 effect=float((raw[-1]-logits[-1]).abs().max()),
                 changeh=float((d-h).abs().max()),changer=float((b-z).abs().max()))
    profile=[]
    for j in range(len(x)):
        # Mean range of current over the six openings, first per fixed order, per cell.
        def span(t):
            a=t[j].reshape(-1,6,t.size(-1))
            return float((a.amax(1)-a.amin(1)).mean())
        profile.append([span(h),span(z),span(s)])
    return dict(panel=n,ticks=len(x),deck=seal(x,y),trace=seal(logits,s),profile=profile,replies=out)


def run(root,i,phase):
    assert sys.flags.isolated and not sys.flags.optimize and phase in ("exam","replay")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    again=phase=="replay"
    for a in (reversed(ARMS) if again else ARMS):
        start=time.monotonic()
        net,p=parent(root,i,a)
        t={n:check(net,p,n,again) for n in (reversed(PANELS) if again else PANELS)}
        fingerprint=dict(seed=i,arm=a,parent=p["endpoint"],code=code(),trials=t)
        dest=path(root,i,a)
        dest.mkdir(parents=True,exist_ok=True)
        fn=dest/(phase+".json")
        if again:assert fingerprint==json.loads((dest/"exam.json").read_bytes())["proof"]
        if fn.exists():assert fingerprint==json.loads(fn.read_bytes())["proof"]
        else:lib.save(fn,dict(proof=fingerprint,elapsed=time.monotonic()-start))
        print("FLYPULSE",i,a,phase,round(time.monotonic()-start,2),flush=True)


if __name__=="__main__":run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3])
