"""BROADLOOM. Broader paired course for the same frozen OPEN transition."""
from pathlib import Path
import sys,os,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import broadloom_cases as w
import broadloom_cell as layer
import loomr as r
from loomr import torch,wire,save,read,sha,checkpoint,restore,case,m,F,guard,base,digest,setup,replay

LESSONS=("prior","current")
PINS=("b79938bd99e3d23a19447cede56df83730c4693cfceba24906b96cfead988dd0",
      "4e64c2a03a2d62a6a704ef1a5f0821951c3f689676cdaa238cd63977cde2cf9e",
      "1ebe92f80f561479bb1074ad340a95fc213d8652bded12f158b1562ffbecdb98")


def source():
    return {**r.source(),**{k:sha(Path(__file__).with_name(k+".py"))for k in
           ("broadloom","broadloom_cell","broadloom_cases")}}


def root(out,channel):
    assert channel in LESSONS
    return out/"v2broadloom"/channel


def folder(out,i,arm):
    assert arm=="joint"and out.name in LESSONS
    return base.folder(out,i,arm)


def new(s,i,arm,course):
    model,opt,cfg=base.new(s,i,arm)
    assert arm=="joint"and course in LESSONS
    torch.manual_seed(cfg["rng"])
    obj=layer.Linked(course,s.book)
    old=obj.state_dict()
    for name in tuple(old):
        if name.startswith("context."):del old[name]
    assert all(torch.equal(v,model.state_dict()[a])for a,v in old.items())
    assert digest(old)==cfg["initial"]
    assert PINS[i-1]==case.old.digest(w.paired(i))
    words=sum((list(v)for v in w.EXAM),[])
    desired=s.desired(words)
    ids=torch.stack([s.word(x)[m.BODY:m.BODY+m.ADDR]for x in words])
    assert torch.unique(ids,dim=0).shape[0]==len(words)
    exact=torch.stack([s.word(v)[-m.COUNT*m.BITS:]for v in words]).reshape(-1,m.COUNT,m.BITS)
    assert ((obj.spell(exact).argmax(-1)==desired)|(desired<0)).all()
    cfg.update(active=sum(v.numel()for v in obj.parameters()),first=digest(obj.state_dict()),label=course,
               extra_code=source(),special=PINS[i-1])
    assert cfg["active"]==12490
    opt=torch.optim.Adam(obj.parameters(),lr=cfg["rate"],foreach=False)
    return obj,opt,cfg


def pick(features,idx):
    return tuple(t[idx]for t in features)


def step(floor,opt,s,i,j,pools,course):
    data=w.draw(i,j,pools)
    front,ask,goal,mode,gap,revoke,ordinary,missing,tail=zip(*data)
    labels=torch.tensor(mode)
    direct=r.tags("depth",i,j)
    # Each conditional request is paired under identical wording, same people
    # and destinations, after accounts differing at one item. Alternate the
    # two kinds so neither the holder nor the destination shortcut suffices.
    start=20 if j%2 else 0
    idx=slice(start,start+12)
    extra=tuple(a+b for a,b in zip(ask[idx],tail[idx]))
    assert all(mode[k]==2 for k in range(36))
    assert " ".join(ask)and len(extra)==12
    lost=missing[idx]
    account=s.lines(front+lost)
    zero=floor.initial(60)
    opt.zero_grad(set_to_none=True)
    mem,m0,_,_=floor(zero,account)
    silence=[m0[:,:3]]
    # Interleave the first branch with an unrelated hold. No target from a
    # later question is an input. The bank must survive these owner turns.
    if j%3==0:
        mem,wait,_,_=floor(mem,s.lines(gap+gap[idx]))
        silence.append(wait[:,:3])
    primary=mem[:48]
    test=ask+extra+extra+revoke[:8]+ordinary[:12]
    pre=torch.cat((primary,primary[idx],mem[48:],primary[:8],primary[-12:]))
    z=s.lines(test)
    _,m1,answer,q=floor(pre,z)
    classes=torch.cat((labels,torch.full((12,),2),torch.ones(20,dtype=torch.long),
                         torch.zeros(12,dtype=torch.long)))
    assert len(test)==len(classes)==92
    before=F.cross_entropy(torch.cat(silence),torch.ones(len(silence)*60,dtype=torch.long))
    route=F.cross_entropy(m1[:,:3],classes)
    yes=classes==2
    depth=torch.cat((direct,direct[idx]))
    event=F.binary_cross_entropy_with_logits(m1[yes,3],depth)
    signs=floor.spell(answer[yes])
    truth=s.desired(goal[:36]+goal[idx])
    spell=F.cross_entropy(signs.flatten(0,1),truth.flatten(),ignore_index=-100)
    loss=spell+before+route+event
    loss.backward()
    grad=torch.nn.utils.clip_grad_norm_(floor.parameters(),1.,foreach=False,error_if_nonfinite=True)
    opt.step()
    right=((signs.argmax(2)==truth)|(truth<0)).all(1)
    predicted=m1[:,:3].argmax(1)
    row=dict(step=j,digest=case.old.digest(data),loss=float(loss.detach()),grad=float(grad),
             words=int(right[:36].sum()),active=36,conditional=int(right[36:].sum()),
             depth=int(((m1[yes,3]>=0.)==depth).sum()),decisions=int((predicted==classes).sum()),
             hush=int((torch.cat(silence).argmax(1)==1).sum()),silent=60*len(silence),
             pairs=int(((predicted[48:60]==2)&(predicted[60:72]==1)&right[36:]).sum()),
             targets=int((truth>=0).sum()),owner_words=int(sum(v.sum() for v in (account[-1],z[-1])))+
                     (sum(len(s.parse(v))for v in gap+gap[idx])if j%3==0 else 0))
    if j==1 or 100<=j<=110 or j==case.STEPS:
        row.update(inputs=digest((account,z)),model=digest(floor.state_dict()),
                   opt=digest(opt.state_dict()),out=digest((mem,m0,m1,answer,q)))
    return row


def fit(src,out,i,course,phase):
    arm="joint"
    assert course in LESSONS and out.name==course
    t0=time.monotonic()
    d=folder(out,i,arm)
    assert phase in ("pre","fit")
    guard(out,t0)
    d.mkdir(parents=True,exist_ok=True)
    parent,s=setup(src,i)
    model,opt,cfg=new(s,i,arm,course)
    path=d/(phase+".json")
    if path.exists():
        assert read(path)["config"]==cfg
        print("checked existing",i,arm,phase)
        return
    pilot=phase=="pre"
    if pilot:
        rows=[]
    else:
        pre=read(d/"pre.json")
        assert pre["config"]==cfg and pre["allow"]==1 and pre["projected"]<=4*3600
        rows=restore(d,model,opt,cfg,100)
        assert rows==pre["tape"][:100]
    pools=case.course(i)
    t=time.monotonic()
    for j in range(len(rows)+1,(110 if pilot else case.STEPS)+1):
        r=step(model,opt,s,i,j,pools,course)
        rows.append(r)
        if j in (100,case.STEPS):
            guard(out,t0)
            checkpoint(d,model,opt,cfg,rows,j)
        if j==110 and not pilot:assert rows==pre["tape"]
        if j%256==0 or j in (1,100,110):
            guard(out,t0)
            print("BROADLOOM",i,course,j,round(r["loss"],4),r["words"],r["decisions"],round(time.monotonic()-t,2),flush=True)
    sec=time.monotonic()-t
    upper=sec/110*case.STEPS*1.25+120 if pilot else pre["projected"]
    assert wire.flat(parent)==cfg["base"] and all(p.grad is None for p in parent.parameters())
    guard(out,t0)
    save(path,dict(config=cfg,tape=rows,projected=upper,allow=int(upper<=4*3600),
                   seconds=sec,elapsed=time.monotonic()-t0,reload=0 if pilot else 10))
    if pilot:
        print("BROADLOOM forecast",i,course,cfg["active"],round(upper,1),flush=True)
        assert upper<=4*3600


def load(out,s,i,kind="joint"):
    d=folder(out,i,kind)
    obj,opt,cfg=new(s,i,kind,out.name)
    final=read(d/"fit.json")
    early=read(d/"pre.json")
    assert cfg["engine"].split("+")[0]==final["config"]["engine"].split("+")[0]
    cfg["engine"]=final["config"]["engine"]
    assert cfg["engine"].endswith("+cpu")
    assert cfg==early["config"]==final["config"]and early["allow"]==1 and final["reload"]==10
    assert final["tape"][:110]==early["tape"]and len(final["tape"])==case.STEPS
    assert restore(d,obj,opt,cfg,case.STEPS)==final["tape"]
    receipt=dict(config=cfg,net=digest(obj.state_dict()),fit=sha(d/"fit.json"),
                 initial=sha(d/"step100.pt"),last=sha(d/f"step{case.STEPS}.pt"))
    return obj.eval().requires_grad_(False),receipt


def place(out,i):
    assert out.name in LESSONS
    return replay.place(out,i)


def check(src):
    w.validate()
    for i in (1,2,3):
        core,s=setup(src,i)
        a,z,config=new(s,i,"joint","prior")
        b,t,cfg=new(s,i,"joint","current")
        old=base.new(s,i,"joint")[0]
        assert config["first"]==cfg["first"]
        lines=s.lines([u[0][0]for u in w.paired(i)[:12]])
        ask=s.lines([u[-1]for u in w.paired(i)[:12]])
        pre=a(a.initial(12),lines)[0]
        with torch.no_grad():
            truth=old(pre,ask)
            for obj in (a,b):
                assert all(torch.equal(u,v)for u,v in zip(obj(pre,ask),truth))
                assert all(torch.equal(u,v)for u,v in zip(obj(pre,ask,"sham"),truth))
        # Only the prior arm may change its routing based on a previous account.
        with torch.no_grad():
            for mod in (a,b):
                mod.context[-1].weight.fill_(.1)
                normal=mod(pre,ask)
                empty=mod(torch.zeros_like(pre),ask)
                assert torch.equal(normal[1],empty[1])==(mod is b)
        assert config["base"]==wire.flat(core)
        print("BROADLOOM",i,"neutral, disjoint paired questions and context check",flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    if sys.argv[1]=="check":check(Path(sys.argv[2]))
    else:
        src,out=map(Path,sys.argv[1:3])
        assert os.environ["CIRCUIT_V2_HOME"]==str(out)
        for v in sys.argv[4:]:
            seed,lesson=v.split("/")
            dest=root(out,lesson)
            dest.mkdir(parents=True,exist_ok=True)
            fit(src,dest,int(seed),lesson,sys.argv[3])
