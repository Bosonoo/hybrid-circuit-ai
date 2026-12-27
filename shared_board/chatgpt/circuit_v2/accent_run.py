"""ACCENT. One transition reads, waits and outputs four mouse currents."""
from pathlib import Path
import sys,os,shutil,time,subprocess
sys.path.insert(0,str(Path(__file__).resolve().parent))
import accent_world as w
import accent_sound as s
import book_cell
from grover_run import torch,nn,digest,save,sha,read


class Hand(nn.Module):
    def __init__(self,kind):
        super().__init__()
        assert kind in ("rc","gru")
        self.kind=kind
        self.inlet=nn.Linear(w.WIDTH,32,bias=False)
        if kind=="rc":
            self.layers=nn.ModuleList(book_cell.Contacts(32,2,False)for _ in range(2))
        else:
            self.recurrent=nn.GRU(32,64,batch_first=True)
            self.outlet=nn.Linear(64,32,bias=False)
        self.drive=nn.Linear(32,4)

    def forward(self,x,state=None):
        v=self.inlet(x)
        if self.kind=="rc":
            if state is None:
                state=tuple((v.new_zeros(len(x),32),v.new_zeros(len(x),32))for _ in self.layers)
            nextstate=[]
            reset=torch.zeros_like(x[:,:,:1],dtype=torch.bool)
            for layer,old in zip(self.layers,state,strict=True):
                v,now=layer(v,old,reset)
                nextstate.append(now)
        else:
            v,nextstate=self.recurrent(v,state)
            v=self.outlet(v)
        return self.drive(book_cell.norm(v)),nextstate


def scripts():
    return {n:sha(Path(__file__).with_name(n)) for n in (
        "accent_words.ps1","accent_sound.py","accent_world.py","accent_run.py",
        "grover_run.py","kinship_cases.py","book_cell.py","book_scan.py")}


def location(home,i,kind,arm):
    assert i in (1,2,3) and kind in ("rc","gru") and arm in w.ARMS
    return home/"v2accent"/str(i)/kind/arm


def model(i,kind):
    torch.manual_seed(1652579+23*i)
    net=Hand(kind)
    opt=torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.01,fused=False,foreach=False)
    return net,opt


def views(home,i,kind,arm):
    bank=s.load(home/"v2accent")
    net,opt=model(i,kind)
    deck=w.Lessons(i)
    settings=dict(code=scripts(),initial=digest(net.state_dict()),voice=s.stamp(bank),
                  seed=i,family=kind,lesson=arm,steps=w.N,batch=w.BATCH,features=w.WIDTH,ticks=w.TIME,
                  count=sum(p.numel()for p in net.parameters()),state=128 if kind=="rc"else 64,
                  decks={tag:digest(deck.exam(tag))for tag in ("old","new")},engine=str(torch.__version__))
    return deck,torch.from_numpy(bank),net,opt,settings


def learn(net,opt,deck,bank,arm,j):
    line,pads,g,m=deck.batch(j)
    x=w.observe(line,pads,bank,arm,"train",m)
    opt.zero_grad(set_to_none=True)
    v,_=net(x)
    loss=w.teach(v,g)
    loss.backward()
    clip=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True,foreach=False)
    opt.step()
    r=dict(step=j,loss=float(loss.detach()),norm=float(clip))
    if j in (1,100,110,w.N)or 101<=j<110:
        r.update(inputs=digest((line,pads,g,m)),observed=digest(x),model=digest(net.state_dict()),
                 optimizer=digest(opt.state_dict()),outputs=digest(v.detach()))
    return r


def store(d,j,settings,net,opt,log):
    path=d/f"step{j}.pt"
    if path.exists():
        assert path.with_suffix(".json").exists()
        r=read(path.with_suffix(".json"))
        assert sha(path)==r["file"] and r["settings"]==settings and r["trace"]==digest(log)
        assert r["model"]==digest(net.state_dict())and r["optimizer"]==digest(opt.state_dict())
        return
    mark=save(path,dict(settings=settings,params=net.state_dict(),opt=opt.state_dict(),tape=log,
                         rng=torch.get_rng_state(),at=j))
    save(path.with_suffix(".json"),dict(settings=settings,file=mark,model=digest(net.state_dict()),
                                       optimizer=digest(opt.state_dict()),trace=digest(log)))


def resume(d,j,settings,net,opt):
    path=d/f"step{j}.pt"
    r=read(path.with_suffix(".json"))
    assert r["settings"]==settings and sha(path)==r["file"]
    data=torch.load(path,map_location="cpu",weights_only=True)
    assert data["at"]==j==len(data["tape"])and data["settings"]==settings
    assert digest(data["tape"])==r["trace"]
    net.load_state_dict(data["params"],strict=True)
    opt.load_state_dict(data["opt"])
    assert digest(net.state_dict())==r["model"]and digest(opt.state_dict())==r["optimizer"]
    torch.set_rng_state(data["rng"])
    return data["tape"]


@torch.no_grad()
def exam(net,bank,arm,deck,reverse,guard):
    out={}
    for tag in (("new","old")if reverse else ("old","new")):
        line,pads,side=deck.exam(tag)
        for view in (reversed(w.VIEWS) if reverse else w.VIEWS):
            rows={}
            offsets=list(range(0,len(line),96))
            for j in (reversed(offsets)if reverse else offsets):
                if not j%960:guard()
                r=slice(j,j+96)
                x=w.observe(line[r],pads[r],bank,arm,view)
                v,_=net(x)
                # No screen focus, teacher device correction or access to labels in the policy.
                score=w.judge(v,side[r])
                rows[j]=(score.numpy().astype("<u2").tobytes().hex(),digest(w.execute(v)))
            out[tag+"_"+view]=dict(flags="".join(rows[j][0]for j in offsets),
                                    events=digest(tuple(rows[j][1]for j in offsets)))
    return out


def run(home,i,kind,arm,phase):
    start=time.monotonic()
    assert phase in ("pre","fit","exam","repeat")
    d=location(home,i,kind,arm)
    assert d.resolve()==d and home==home.resolve()==Path(os.environ["CIRCUIT_V2_HOME"])
    assert not any((x/".git").exists()for x in (home,*home.parents))
    def guard():
        if time.monotonic()-start>7200 or shutil.disk_usage(home).free<17*2**30:
            raise RuntimeError("time or storage guard")
    guard()
    d.mkdir(exist_ok=True,parents=True)
    dest=d/(phase+".json")
    deck,bank,net,opt,cfg=views(home,i,kind,arm)
    if dest.exists():
        assert read(dest)["settings"]==cfg
        return
    def done(value):
        guard()
        save(dest,dict(settings=cfg,elapsed=time.monotonic()-start,**value))
    if phase in ("pre","fit"):
        log=[]
        first=1
        pilot=phase=="pre"
        if not pilot:
            pre=read(d/"pre.json")
            assert pre["allow"]and pre["settings"]==cfg and pre["projection"]<=7200
            log=resume(d,100,cfg,net,opt)
            assert log==pre["log"][:100]
            first=101
        times=[]
        for j in range(first,111 if pilot else w.N+1):
            if not j%200:guard()
            t=time.monotonic()
            log.append(learn(net,opt,deck,bank,arm,j))
            times.append(time.monotonic()-t)
            if j==100 or j==w.N:store(d,j,cfg,net,opt,log)
            if j==110 and not pilot:assert log==pre["log"]
        if pilot:
            forecast=sum(times)/110*w.N*1.25+120
            done(dict(log=log,seconds=sum(times),projection=forecast,allow=int(forecast<=7200)))
            print("ACCENT",i,kind,arm,"110 pilot",round(forecast,2),forecast<=7200,flush=True)
        else:
            done(dict(restart=10,log=log,seconds=sum(times),at=w.N))
            print("ACCENT",i,kind,arm,"2400 verified",round(sum(times),2),flush=True)
        return
    fit=read(d/"fit.json")
    assert fit["settings"]==cfg and fit["log"]==resume(d,w.N,cfg,net,opt)
    assert fit["log"][:110]==read(d/"pre.json")["log"]
    before=digest(net.state_dict())
    net.eval().requires_grad_(False)
    proof=exam(net,bank,arm,deck,phase=="repeat",guard)
    assert digest(net.state_dict())==before
    if phase=="repeat": assert read(d/"exam.json")["proof"]==proof
    done(dict(proof=proof,model=before))
    print("ACCENT",i,kind,arm,phase,round(time.monotonic()-start,2),flush=True)


@torch.no_grad()
def checks(home):
    bank=torch.from_numpy(s.load(home/"v2accent"))
    w.fixtures(bank)
    a,b,g,m=w.Lessons(1).batch(1)
    x=w.observe(a,b,bank,"speech","train",m)
    for kind in ("rc","gru"):
        net,_=model(1,kind)
        v,_=net(x)
        first,old=net(x[:,:20])
        tail,_=net(x[:,20:],old)
        err=(v-torch.cat([first,tail],1)).abs().max().item()
        assert err<1.e-5
        assert torch.equal(v[:,:20],net(x.clone().index_fill(1,torch.arange(20,34),0.))[0][:,:20])
        shadow=v.clone()
        w.judge(v,-g)
        assert torch.equal(shadow,net(x)[0])
        print(kind,sum(p.numel()for p in net.parameters()),err)
    print("No target leakage, chunk and causal checks passed")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    home=Path(sys.argv[1])
    if sys.argv[2:]==["check"]:checks(home)
    elif sys.argv[2]=="course":
        assert len(sys.argv)>3
        for case in sys.argv[3:]:
            i,kind,arm=case.split("/")
            d=location(home,int(i),kind,arm)
            for phase in ("pre","fit","exam","repeat"):
                subprocess.run([sys.executable,"-I","-B",str(Path(__file__).resolve()),str(home),
                                i,kind,arm,phase],check=True,timeout=7900)
    else:
        assert len(sys.argv)==6
        run(home,int(sys.argv[2]),*sys.argv[3:])
