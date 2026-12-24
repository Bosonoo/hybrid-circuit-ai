"""FLYSTITCH. Compare consequence-carrying lessons with the identical earlier triplets."""
from pathlib import Path
import sys,time,shutil,json
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import flybalance_run as base
import flystitch_cases as deck
from flybalance_run import lib,fold,seal,read

ARMS=("measured","local","tied","gru5","balance","slots","islands","gru49")
MODES=("short","linked","detached")
TESTS=tuple((a,b)for a in ARMS for b in MODES[:3 if a in ARMS[:2]else 2])


def place(root,i,a,b):
    assert (a,b)in TESTS and i in (1,2,3)
    return root/("v2flystitch"+str(i))/a/b


def codes():
    return {**base.scripts(),**{"stitch_"+k:seal(Path(__file__).with_name("flystitch_"+k+".py").read_bytes())
                                for k in ("cases","run")}}


def initial(pair,a,i):
    if a=="measured":return base.old.make(a,i,pair)[0]
    if a=="balance":return base.policy(pair,a,i)[0]
    return fold.c.make(a,i)


def lineage(root,pair,header,a,i):
    if a in ("measured","balance"):
        d=base.site(root,i)/a
        cert,ref=[read(d/(q+".json"))["proof"]for q in ("fit","repeat")]
        assert cert==ref and cert["code"]==base.scripts()and cert["header"]==header
        if a=="measured":
            d=base.old.site(root,i)/a
            start=cert["last"]
            cert=base.stored(root,a,i)
            assert cert["last"]==start
        m=initial(pair,a,i)
        f=d/"final.pt"
        assert cert["weights"]==seal(f.read_bytes())and lib.digest(m)==cert["first"]
        m.load_state_dict(torch.load(f,map_location="cpu",weights_only=True))
    else:
        d=fold.site(root,i)/a
        m,cert=base.old.parent(root,i,a)
    assert lib.digest(m)==cert["last"]
    assert (cert["seed"],cert["arm"])==(i,a)
    assert lib.digest(initial(pair,a,i))==cert["first"]
    return m,cert,seal((d/"repeat.json").read_bytes())


def flow(net,x,mode):
    if mode!="detached":return net.flow(x)
    s=None
    log=[]
    hist=[]
    for section in x.split([16,12,12,12]):
        z,u=net.flow(section,s)
        log.append(z)
        hist.append(u)
        s=u[-1].detach()
    return torch.cat(log),torch.cat(hist)


def step(net,opt,i,j,mode):
    x,y,e,orig=deck.practice(i,j)
    opt.zero_grad(set_to_none=True)
    a,s=flow(net,x,mode)
    if j==1:
        with torch.no_grad():
            check,h=flow(net,x,"linked"if mode=="detached"else "detached")
        assert torch.equal(a,check)and torch.equal(s,h)
    prob=a[e]
    costs=F.cross_entropy(prob.flatten(0,1),y.flatten(),reduction="none").view_as(y)
    loss=.25*costs[0].mean()+.75*costs[1:].mean()
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True,foreach=False)
    opt.step()
    assert torch.isfinite(loss) and torch.isfinite(a).all()and torch.isfinite(s).all()
    return dict(step=j,original=orig,new=seal(x,y),state=seal(a,s),end=lib.digest(net),
                grad=float(norm),loss=float(loss.detach()),right=int((prob.argmax(-1)==y).sum()))


def learn(d,net,proof,i,mode,again):
    opt=torch.optim.Adam(net.parameters(),lr=.01,foreach=False)
    early=d/"early.pt"
    final=d/"final.pt"
    if again:
        prev=read(d/"fit.json")
        v=prev["proof"]
        assert v["early"]==seal(early.read_bytes()) and v["weights"]==seal(final.read_bytes())
        k=torch.load(early,map_location="cpu",weights_only=True)
        log=prev["log"]
        assert k["begin"]==proof and k["log"]==log[:100]
        lib.install(net,opt,k)
        with torch.no_grad():recovery=seal(*net.flow(k["after"],k["carry"]))
        assert recovery==v["recovery"]
        for j in range(101,111):assert step(net,opt,i,j,mode)==log[j-1]
        net.load_state_dict(torch.load(final,map_location="cpu",weights_only=True))
    else:
        assert not early.exists()and not final.exists()
        log=[]
        for j in range(1,513):
            log.append(step(net,opt,i,j,mode))
            if j==100:
                with torch.no_grad():
                    x,_,_,_=deck.practice(i,81479)
                    s=net.flow(x[:23])[1][-1].clone()
                    tail=x[23:].clone()
                    recovery=seal(*net.flow(tail,s))
                with early.open("xb")as f:
                    torch.save(dict(begin=proof,log=log,after=tail,carry=s,**lib.state(net,opt)),f)
        with final.open("xb")as f:torch.save(net.state_dict(),f)
    assert lib.digest(net)==log[-1]["end"]
    assert proof["old"]==seal(bytes.fromhex("".join(v["original"]for v in log)))
    proof.update(early=seal(early.read_bytes()),weights=seal(final.read_bytes()),recovery=recovery,
                 new=seal(bytes.fromhex("".join(q["new"]for q in log))))
    return log


@torch.no_grad()
def panel(net,n,again):
    started=time.monotonic()
    x,y,ends=deck.panel(n)
    data={}
    hashes={}
    # Split only between independent histories. All six starts share their events.
    for b in reversed(range(4))if again else range(4):
        r=slice(384*b,384*(b+1))
        logits,state=net.flow(x[:,r])
        assert torch.isfinite(logits).all()and torch.isfinite(state).all()
        hashes[b]=seal(logits,state)
        top=logits[ends].topk(2,dim=-1).values
        pred=logits[ends].argmax(-1)
        pred[top[:,:,0]-top[:,:,1]<=1e-6]=6
        group=state[ends].view(n+1,64,6,-1)
        collision=torch.zeros((n+1,64),dtype=torch.bool)
        for u,v in deck.c.PAIRS:
            collision|=(group[:,:,u]==group[:,:,v]).all(-1)
        data[b]=(pred,collision)
        del logits,state,group
    pred,col=[torch.cat([data[b][j]for b in range(4)],dim=1)for j in (0,1)]
    keep=pred==y
    ordered=pred.view(n+1,-1,6).sort(-1).values
    repeats=((ordered[:,:,1:]==ordered[:,:,:-1])&(ordered[:,:,1:]<6)).any(-1)
    whole=keep.view(n+1,-1,6).all(-1)
    assert not (col&whole).any()
    assert (col[:-1]<=col[1:]).all()
    first=torch.where(keep,n+1,torch.arange(n+1)[:,None]).amin(0)
    changed=y[1:]!=y[:-1]
    imagined=x[4::4,:,14].bool()
    assert not (changed&imagined).any()
    counts=[]
    for j in range(n+1):
        r=dict(position=j,right=int(keep[j].sum()),collisions=int(col[j].sum()),
               six=int(whole[j].sum()),duplicates=int(repeats[j].sum()),first=int((first==j).sum()),
               doubts=int((pred[j]==6).sum()))
        for label,mask in (("move",changed),("quiet",~changed&~imagined),("imagine",imagined)):
            valid=mask[j-1]if j else torch.zeros_like(keep[0])
            prev=keep[j-1]if j else torch.ones_like(keep[0])
            r[label]=int(valid.sum())
            r[label+"_right"]=int((valid&keep[j]).sum())
            r[label+"_broken"]=int((valid&prev&~keep[j]).sum())
            r[label+"_fixed"]=int((valid&~prev&keep[j]).sum())
        counts.append(r)
    code="".join("abcdefx"[z]for z in pred[-1].tolist())
    return dict(tape=seal(bytes.fromhex("".join(hashes[j]for j in range(4)))),choices=seal(pred),
                evidence=seal(x),target=seal(y),final=code,first=first.tolist(),stats=counts),time.monotonic()-started


def fixture(pair):
    assert deck.audit()==256
    for a in ARMS:
        n=initial(pair,a,1)
        x,y,_,_=deck.practice(1,1)
        alt=x.clone()
        alt[27:]=0
        with torch.no_grad():
            s,h=n.flow(x)
            u,v=n.flow(alt)
            assert torch.equal(u[:27],s[:27])and torch.equal(v[:27],h[:27])
            b,c=flow(n,x,"detached")
            assert torch.equal(s,b)and torch.equal(h,c)
            tail=n.flow(x[21:],h[20])
            assert torch.equal(s[21:],tail[0])and torch.equal(h[21:],tail[1])
    print("FLYSTITCH intact",len(ARMS),flush=True)


def process(root,pair,header,i,a,b,again):
    assert shutil.disk_usage(root).free>=17*2**30
    d=place(root,i,a,b)
    d.mkdir(exist_ok=True,parents=True)
    target=d/("repeat.json"if again else"fit.json")
    started=time.monotonic()
    prior,q,stamp=lineage(root,pair,header,a,i)
    net=initial(pair,a,i)
    proof=dict(seed=i,arm=a,mode=b,code=codes(),previous=stamp,first=q["first"],old=q["course"],
               version=str(torch.__version__),size=net.n,width=net.width,header=header)
    if target.exists():
        done=read(target)["proof"]
        assert all(done[k]==v for k,v in proof.items())
        if again:assert done==read(d/"fit.json")["proof"]
        if b!="short":assert done["weights"]==seal((d/"final.pt").read_bytes())
        return
    if b=="short":
        log=[]
        net=prior
    else:log=learn(d,net,proof,i,b,again)
    proof.update(last=lib.digest(net),panels={})
    train=time.monotonic()-started
    net.eval()
    timing={}
    for n in reversed(deck.LENGTHS)if again else deck.LENGTHS:
        proof["panels"][str(n)],timing[str(n)]=panel(net,n,again)
    if again:assert proof==read(d/"fit.json")["proof"]
    lib.save(target,dict(proof=proof,log=[]if again else log,seconds=time.monotonic()-started,
                         training=train,times=timing))
    print("FLYSTITCH",i,a,b,target.stem,round(time.monotonic()-started,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    root,source=map(Path,sys.argv[1:3])
    pair,head=base.wire.load(source)
    head=json.loads(json.dumps(head))
    mode=sys.argv[3]
    if mode=="fixture":fixture(pair)
    else:
        assert mode in ("fit","repeat")
        seeds=list(map(int,sys.argv[4:]))
        assert seeds
        for a,b in reversed(TESTS)if mode=="repeat"else TESTS:
            for i in seeds:process(root,pair,head,i,a,b,mode=="repeat")
