"""DAMASK. Two matched continuations of one BROADLOOM prior checkpoint."""
from pathlib import Path
import sys,os,time,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import damask_cases as course
import broadloom as bl
from broadloom import torch,F,m,wire,base,digest,setup,save,read,restore,guard,sha
from damask_cases import q,w

PINS=("84469a9e1182cc3e599bd7dcde785ff15ccd53690c8300ffad50dae511c402aa",
      "643014b0045999d34c72f937238204555949da8bb2a797621cf47811a8716146",
      "c80502653333b2f118a13956c44f6b2459bdd7cc2426eebac2ee223749b11622")
LR=.0015


def code():
    return {**bl.source(),"damask_cases":sha(Path(course.__file__)),"damask_fit":sha(Path(__file__))}


def folder(out,i,arm):
    assert arm in course.ARMS and i in (1,2,3)
    assert out==out.resolve()and out.is_dir()and not any((p/".git").exists()for p in (out,*out.parents))
    d=out/f"v2damask{i}"/arm
    assert d==d.resolve()
    return d


class Links(bl.layer.Linked):
    """Revision of the deposit only. No increase in learned or persistent state."""
    def __init__(self,book,arm):
        super().__init__("prior",book)
        assert arm in course.ARMS
        self.arm=arm
        self.d=float(arm=="residual")

    def forward(self,old,seen,variant="normal"):
        assert variant in ("normal","writer","single")
        addr,prob,query,route=self.activity(seen)
        value=prob@seen[1]
        predicted=(addr@old)*prob.sum(-1,keepdim=True)
        incoming=addr.transpose(1,2)@(value-self.d*predicted)
        updated=(old+incoming).clamp(-1.,1.)
        mode=route+self.evidence(old,query,route)
        answer,paths=self.return_signal(old,query,mode)
        if variant=="single":answer=paths[:,0]
        return updated,mode,answer,query


def init(s,out,i,arm):
    root=bl.root(out,"prior")
    ref,proof=bl.load(root,s,i)
    seed=4997321+53*i
    torch.manual_seed(seed)
    layer=Links(s.book,arm)
    layer.load_state_dict(ref.state_dict(),strict=True)
    assert digest(layer.state_dict())==proof["net"]
    count=sum(v.numel()for v in layer.parameters())
    assert count==12490
    with torch.no_grad():
        e=s.lines([row[0][0]for row in course.lesson(i,1,q.course(i))[:12]])
        v=s.lines([row[0][1]for row in course.lesson(i,1,q.course(i))[:12]])
        blank=ref.initial(12)
        a=ref(blank,e)
        b=layer(blank,e)
        assert all(torch.equal(k,h)for k,h in zip(a,b))
        first=ref(a[0],v)
        changed=layer(a[0],v)
        assert all(torch.equal(k,h)for k,h in zip(first[1:],changed[1:]))
        assert torch.equal(first[0],changed[0])==(arm!="residual")
    choice=course.STEPS
    cfg=dict(seed=i,arm=arm,base=wire.PARENTS[i-1],count=count,first=proof["net"],
             source=proof["last"],code=code(),steps=choice,rate=LR,rng=seed,d=layer.d,
             exam=PINS[i-1],engine=str(torch.__version__),practice=course.SEED)
    opt=torch.optim.Adam(layer.parameters(),lr=LR,foreach=False)
    return layer,opt,cfg


def step(net,opt,s,i,j,pools):
    examples=course.lesson(i,j,pools)
    n=len(examples)
    assert n==32
    questions=list(zip(*(x[0]for x in examples)))
    goals=list(zip(*(x[1]for x in examples)))
    normal=[v[2]for v in examples]
    # One causal state. Unroll through both intervening questions and the change.
    # The ninth request branches at the pre-cancellation state. No teacher
    # answer is supplied to the transition, even on an earlier wrong guess.
    depth=[]; wanted=[]; proposals=[]; routes=[]; expected=[]; tags=[]
    opt.zero_grad(set_to_none=True)
    memory=net.initial(n)
    for k,turn in enumerate((*questions,normal)):
        signals=s.lines(turn)
        post,mode,tap,key=net(memory,signals)
        if k<7:memory=post
        routes.append(mode[:,:3])
        if k in (1,2,4,5,6):
            target=s.desired(goals[k])
            depth.append(mode[:,3])
            wanted.append(target)
            proposals.append(tap)
            tags.append(torch.full((n,),float(k in (2,5,6))))
            which=2
        else:which=int(k!=8)
        expected.append(torch.full((n,),which,dtype=torch.long))
    route=torch.cat(routes)
    actions=torch.cat(expected)
    use=torch.cat(depth)
    hops=torch.cat(tags)
    gold=torch.cat(wanted)
    talk=net.spell(torch.cat(proposals))
    losses=(F.cross_entropy(route,actions),F.binary_cross_entropy_with_logits(use,hops),
            F.cross_entropy(talk.flatten(0,1),gold.flatten(),ignore_index=-100))
    loss=sum(losses)
    if not torch.isfinite(loss):raise ArithmeticError("Non-finite loss")
    loss.backward()
    grad=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True,foreach=False)
    opt.step()
    bits=((talk.argmax(-1)==gold)|(gold<0)).all(-1).view(5,n)
    gates=(route.argmax(-1)==actions).view(9,n)
    row=dict(step=j,digest=q.old.digest(examples),loss=float(loss.detach()),grad=float(grad),
            route=int(gates.sum()),words=int(bits.sum()),depth=int(((use>=0)==hops).sum()),
            spell=int((gold>=0).sum()),combined=int((bits.all(0)&gates.all(0)).sum()),
            changed=int(bits[3,1::2].sum()),held=int(bits[3,::2].sum()),other=int(bits[4].sum()))
    if j in (1,course.STEPS)or 100<=j<=110:
        row.update(model=digest(net.state_dict()),opt=digest(opt.state_dict()),
                   output=digest((memory,route,use,torch.cat(proposals))),
                   inputs=digest((gold,actions,hops)))
    return row


def checkpoint(d,floor,opt,config,rows,at):
    assert len(rows)==at and at in (100,course.STEPS)
    f=d/f"step{at}.pt"
    doc=dict(params=floor.state_dict(),optimizer=opt.state_dict(),rng=torch.get_rng_state(),
             config=config,tape=rows,step=at)
    if f.exists():
        assert digest(torch.load(f,map_location="cpu",weights_only=True))==digest(doc)
    else:save(f,doc)
    pin=dict(file=sha(f),step=at,config=q.old.digest(config),
             model=digest(doc["params"]),optimizer=digest(doc["optimizer"]),tape=q.old.digest(rows))
    receipt=f.with_suffix(".json")
    if receipt.exists():assert read(receipt)==pin
    else:save(receipt,pin)


def fit(home,out,i,arm,phase):
    assert arm in course.ARMS[1:]and phase in ("pre","fit")
    begin=time.monotonic()
    d=folder(out,i,arm)
    guard(out,begin)
    d.mkdir(parents=True,exist_ok=True)
    core,s=setup(home,i)
    learner,opt,cfg=init(s,out,i,arm)
    loc=d/(phase+".json")
    if loc.exists():
        assert read(loc)["config"]==cfg
        print("Previously completed",i,arm,phase,flush=True)
        return
    pilot=phase=="pre"
    if pilot:rows=[]
    else:
        early=read(d/"pre.json")
        assert early["config"]==cfg and early["upper"]<=14400
        rows=restore(d,learner,opt,cfg,100)
        assert rows==early["tape"][:100]
    t=time.monotonic()
    pools=q.course(i)
    for j in range(len(rows)+1,(110 if pilot else course.STEPS)+1):
        item=step(learner,opt,s,i,j,pools)
        rows.append(item)
        if j in (100,course.STEPS):
            guard(out,begin)
            checkpoint(d,learner,opt,cfg,rows,j)
        if j==110 and not pilot:assert rows==early["tape"]
        if not j%128 or j in (1,100,110):
            guard(out,begin)
            print("DAMASK",i,arm,j,round(item["loss"],4),item["words"],item["combined"],
                  round(time.monotonic()-t,2),flush=True)
    seconds=time.monotonic()-t
    predicted=seconds*course.STEPS*1.25/110+120 if pilot else early["upper"]
    assert wire.flat(core)==cfg["base"]and all(p.grad is None for p in core.parameters())
    guard(out,begin)
    save(loc,dict(config=cfg,tape=rows,upper=predicted,seconds=seconds,elapsed=time.monotonic()-begin))
    print("DAMASK projected upper",round(predicted,1),"s",flush=True)
    assert predicted<=14400


def load(s,out,i,arm):
    net,opt,cfg=init(s,out,i,arm)
    if arm=="original":
        return net.eval().requires_grad_(False),dict(base=cfg["source"],state=cfg["first"],version=arm)
    d=folder(out,i,arm)
    early=read(d/"pre.json")
    scored=read(d/"fit.json")
    assert cfg["engine"].split("+")[0]==scored["config"]["engine"].split("+")[0]
    cfg["engine"]=scored["config"]["engine"]
    assert cfg["engine"].endswith("+cpu") and cfg==early["config"]==scored["config"]
    assert early["upper"]<=14400 and early["tape"]==scored["tape"][:110]
    tape=restore(d,net,opt,cfg,course.STEPS)
    assert tape==scored["tape"] and len(tape)==course.STEPS
    return net.eval().requires_grad_(False),dict(base=cfg["source"],state=digest(net.state_dict()),
           version=arm,fit=sha(d/"fit.json"),resume=sha(d/"step100.pt"),final=sha(d/f"step{course.STEPS}.pt"))


def check(home,out,starts):
    course.verify()
    for i in starts:
        core,s=setup(home,i)
        assert q.old.digest({k:course.exam(i,k)for k in course.PANELS})==PINS[i-1]
        data=[x for p in course.PANELS for x in course.exam(i,p)]
        for row in data:
            for sentence in row[0]:
                assert s.ids(sentence)
            assert len(s.desired(row[1]))==8
        models=[init(s,out,i,k)for k in course.ARMS]
        assert len({cfg["first"]for _,_,cfg in models})==1
        words=sum(course.FRESH,[])
        signs=torch.stack([s.word(x)[-m.COUNT*m.BITS:]for x in words]).view(-1,m.COUNT,m.BITS)
        truth=s.desired(words)
        assert all(((net.spell(signs).argmax(-1)==truth)|(truth<0)).all()for net,_,_ in models)
        assert len({tuple(s.word(x)[m.BODY:m.BODY+m.ADDR].tolist())for x in words})==48
        assert wire.flat(core)==wire.PARENTS[i-1]
        print(i,"assignment, input, identity, update and spelling checks passed",flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    home,out=map(Path,sys.argv[1:3])
    assert os.environ["CIRCUIT_V2_HOME"]==str(out)
    if sys.argv[3]=="check":check(home,out,[int(v)for v in sys.argv[4:]])
    else:
        for pair in sys.argv[4:]:
            seed,arm=pair.split("/")
            fit(home,out,int(seed),arm,sys.argv[3])
