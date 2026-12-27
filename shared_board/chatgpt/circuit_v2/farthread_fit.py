"""FARTHREAD. Learn the word selection residual with the complete frozen actor present."""
from pathlib import Path
import sys,time,random,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import farthread_cell as f
import farthread_cases as cases
from farthread_cell import torch,F,Extra,Insert,measures,initial,EXTRA
from farthread_cases import ARMS,KINDS,PAIRED,case,pin,parts
from loom_counts import rows
from worldschool_clock import guard
import mixing_studio as studio
from mixing_studio import fingerprint,wire,sha,read,save

TRIAL=1280
PINS=("36f0e536fbaffc1d4115a8b858fdb34d558e52804e0696db1c8d2507afd3c76d",
      "dd9819320c309d539844ddfcb15c2dfb34290d5c61f2b38e3df937ce0630e9a2",
      "3058c432240543a8d3b7f7bd9f8f500b8de3d4ab289ce12a1742bbbc2735f888")


def path(home,i,arm):
    assert arm in (*ARMS,"parent")and i in (1,2,3)and home.is_dir()
    d=home/"v2farthread27"/(arm+str(i))
    assert d.resolve()==d and not any((p/".git").exists()for p in (d,*d.parents))
    return d


def ref(i):
    r,=[q for q in rows("runs","patchwork")if (q["seed"],q["arm"])==(i,"mixed")]
    assert r["parameters"]==52605371 and pin(cases.deck(i))==PINS[i-1]
    h={k:sha(Path(__file__).with_name(k+".py"))for k in ("farthread_cases","farthread_cell",
          "farthread_fit","mixing_studio","patchwork_cases","patchwork_lines")}
    return dict(seed=i,writer=r["model"],exam=r["exam"],deck=PINS[i-1],code=pin(h))


def practice(i):
    prompts=[]
    anchors=[]
    group=[]
    for j in range(1,641):
        lesson=case.train(i,j,"mixed")
        group.append(pin(lesson))
        for history in lesson:
            for text,_,kind,role,_ in history:
                if not role or kind==case.c.CANCEL:continue
                k=case.base.pattern.findall(text).index(role[0])
                (prompts if kind==case.WORD else anchors).append((text,k))
    assert len(prompts)==3584 and anchors
    held={x[1]for phrases in cases.deck(i).values()for x in phrases}
    assert not (held&{q for q,k in prompts})
    pool=prompts+anchors
    rng=random.Random(39281+73*i)
    order=[[rng.randrange(len(prompts))for _ in range(24)]+
           [rng.randrange(len(prompts),len(pool))for _ in range(8)]for _ in range(TRIAL)]
    return pool,order,dict(word=len(prompts),anchor=len(anchors),source=pin(group),batch=pin(order),
                           selection=pin(pool),unique=len({q for q,k in prompts}))


@torch.no_grad()
def featurise(surface,floor,lines):
    assert all(parts(t)==surface.parse(t)for t in lines)
    width=max(len(parts(s))for s in lines)
    batches=[]
    for j in range(0,len(lines),128):
        info=surface.lines(lines[j:j+128],width=width)
        z,addr=initial(floor,info)
        batches.append((info[0],info[2],z,addr))
    return tuple(torch.cat(v) for v in zip(*batches,strict=True))


def update(net,opt,sample):
    x,valid,z,addr,wanted=sample
    opt.zero_grad(set_to_none=True)
    delta=net(x,valid)
    scores,seen,_=measures(z,delta,addr,valid)
    loss=F.cross_entropy(scores,wanted)+.25*F.cross_entropy(seen,wanted)
    assert loss.isfinite()
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True,foreach=False)
    opt.step()
    return dict(loss=float(loss.detach()),norm=float(norm),right=int((scores.argmax(1)==wanted).sum()),
                projected=int((seen.argmax(1)==wanted).sum()))


def snapshot(d,j,stuff):
    loc=d/f"step{j}.pt"
    digest=fingerprint(stuff)
    if not loc.exists():save(loc,stuff)
    assert fingerprint(torch.load(loc,map_location="cpu",weights_only=True))==digest
    return dict(hash=digest,file=sha(loc))


def checkpoint(d,j,cfg,mark):
    loc=d/f"step{j}.pt"
    assert loc==loc.resolve()and sha(loc)==mark["file"]
    q=torch.load(loc,map_location="cpu",weights_only=True)
    assert q["step"]==j and q["cfg"]==cfg and fingerprint(q)==mark["hash"]
    return q


def fit(home,i,arm,phase):
    assert phase in ("pre","fit")and arm in ARMS
    t=time.monotonic()
    parent=ref(i)
    d=path(home,i,arm)
    d.mkdir(exist_ok=True,parents=True)
    out=d/(phase+".json")
    temp=[guard(home)]
    if out.is_file():
        old=read(out)
        assert old["cfg"]["base"]==parent and old["cfg"]["arm"]==arm
        checkpoint(d,100 if phase=="pre"else TRIAL,old["cfg"],old["mark"])
        return
    actor=studio.load_model(home,i,"mixed")
    actor.surface.mem={}
    floor=actor.net.floor
    pool,order,course=practice(i)
    labels=torch.tensor([j for s,j in pool])
    cache=featurise(actor.surface,floor,[text for text,y in pool])+ (labels,)
    seed=39281+73*i
    torch.manual_seed(seed)
    net=Extra(arm)
    cfg=dict(base=parent,arm=arm,course=course,engine=str(torch.__version__),seed=seed,lr=.003,
             token_budget=TRIAL*32,coefficients=EXTRA+52605371,first=fingerprint(net.state_dict()),
             input_hash=fingerprint(cache))
    block=actor.surface.lines([s for s,v in pool[:24]])
    inserted=Insert(floor,net)
    first=floor.activity(block)
    assert all(torch.equal(a,b)for a,b in zip(first,inserted.activity(block),strict=True))
    opt=torch.optim.Adam(net.parameters(),lr=.003,foreach=False)
    rows0=[]
    early=phase=="pre"
    if not early:
        prior=read(d/"pre.json")
        assert cfg==prior["cfg"]and len(prior["rows"])==110
        r=checkpoint(d,100,cfg,prior["mark"])
        net.load_state_dict(r["net"])
        opt.load_state_dict(r["opt"])
        rows0=prior["rows"][:100]
        assert pin(rows0)==r["log"]
    for j in range(len(rows0)+1,(110 if early else TRIAL)+1):
        if j%200==0:
            temp.append(guard(home))
            assert time.monotonic()-t<3600
        idx=torch.tensor(order[j-1])
        row=update(net,opt,[x.index_select(0,idx)for x in cache])
        row.update(j=j)
        if 100<=j<=110 or j==TRIAL or j==1:
            row.update(net=fingerprint(net.state_dict()),optim=fingerprint(opt.state_dict()))
        if j==2:assert all(v.grad is not None and v.grad.abs().sum()>0 for v in net.parameters())
        if 101<=j<=110 and not early:assert row==prior["rows"][j-1]
        rows0.append(row)
        if j in (100,TRIAL):
            mark=snapshot(d,j,dict(step=j,cfg=cfg,net=net.state_dict(),opt=opt.state_dict(),log=pin(rows0)))
    assert fingerprint(actor.net.state_dict())==parent["writer"]
    assert not any(v.grad is not None for v in actor.net.parameters())
    elapsed=time.monotonic()-t
    assert elapsed<3600
    save(out,dict(cfg=cfg,mark=mark,rows=rows0,replay=0 if early else 10,seconds=elapsed,peak=max(temp)))
    print("FARTHREAD",i,arm,phase,len(rows0),round(elapsed,1),round(rows0[-1]["loss"],4),flush=True)


def load(home,i,arm,device="cpu"):
    d=path(home,i,arm)
    early,done=[read(d/(key+".json"))for key in ("pre","fit")]
    cfg=done["cfg"]
    assert cfg==early["cfg"]and cfg["arm"]==arm and cfg["base"]==ref(i)
    assert early["rows"]==done["rows"][:110]and done["replay"]==10
    assert len(done["rows"])==TRIAL and cfg["coefficients"]==52605371+EXTRA
    assert cfg["engine"].split("+")[0]==str(torch.__version__).split("+")[0]
    for result,j in ((early,100),(done,TRIAL)):
        z=checkpoint(d,j,cfg,result["mark"])
        assert z["log"]==pin(result["rows"][:j])and fingerprint(z["net"])==result["rows"][j-1]["net"]
    q=Extra(arm)
    q.load_state_dict(z["net"])
    return q.eval().requires_grad_(False).to(device),done


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    home=Path(sys.argv[1])
    for tag in sys.argv[3:]:
        i,a=tag.split("/")
        fit(home,int(i),a,sys.argv[2])
