"""Preparatory goal training for DISTAFF. No incident table in distaff_cell."""
from pathlib import Path
import random,hashlib,sys,time,math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import canticle_cases as cases
from canticle_cases import pin,TALE
import distaff_cell as dc
from distaff_cell import torch,GOAL,PATH,SENSORY
from torch.nn import functional as F
from farthread_fit import snapshot,checkpoint,read,save,guard,fingerprint,sha,studio
from loom_counts import rows

EPOCH=1280
ROOT="v2distaff27"
ITEMS=tuple(cases.SCENES)


def lessons(i):
    """One representative per cued pair and two ordinary turns per lesson group."""
    cues=[]
    plain=[]
    other=[]
    r=random.Random(357001+13*i)
    for j in range(1,641):
        batch=cases.train(i,j,"linked")
        item,k,_,_,extra=cases.plan(i)[j]
        examples=[a for h in batch[:2]for a in h if a[2]==TALE]
        assert len(examples)==2 and examples[0][:2]==examples[1][:2]
        text,story,_,roles,_=examples[0]
        assert roles[0]==item
        action,result=cases.SCENES[item].lessons[k][1:]
        assert action in story and result in story
        if extra:
            assert text.endswith(extra)
            cues.append((text,3*ITEMS.index(item)+k))
            plain.append((text[:-len(extra)],-1))
        pool=[a[0]for chain in batch for a in chain if a[2]!=TALE]
        other.extend((s,-1)for s in r.sample(pool,2))
    assert len(cues)==len(plain)==512 and len(other)==1280
    assert len({v for s,v in cues})==36
    held={s for h in cases.test.deck(i)for a in h[3].values()for s in a}
    assert held.isdisjoint(s for s,k in cues+plain+other)
    return cues,plain,other


def signs():
    # Fixed teaching vectors made solely from the practice action and result.
    def key(action,result):
        word=hashlib.sha256((action+"\n"+result).encode()).digest()
        return [1. if word[j//8]>>(j%8)&1 else -1. for j in range(GOAL)]
    table=torch.tensor([key(action,result)for item in ITEMS for _,action,result in cases.SCENES[item].lessons])
    assert table.shape==(36,96)and torch.unique(table,dim=0).size(0)==36
    return table


def where(home,i):
    assert i in (1,2,3)and home.is_dir()and home==home.resolve()
    d=home/ROOT/("source"+str(i))
    assert d.resolve()==d and not any((p/".git").exists()for p in (d,*d.parents))
    return d


def surface_id(s):
    return fingerprint((s.body,s.key,s.book))


def code():
    return {k:sha(Path(__file__).with_name(k+".py"))for k in (
        "distaff_cell","distaff_prepare","farthread_fit","canticle_cases","brocade_cases",
        "brocade_events","patchwork_cases","mixing_studio","storyfork_cases","loom_cell")}


def register(i):
    parent,=[q for q in rows("runs","studio")if (q["arm"],q["seed"])==("mixed",i)]
    return dict(i=i,code=pin(code()),writer=parent["weights"],parent=parent["package"],
                seed=839603+4171*i,corpus=cases.held(i),targets=fingerprint(signs()),size=SENSORY,
                steps=EPOCH,lr=.003,words=16,stems=8,negative=8,clip=1.)


def sample(i,seed):
    groups=lessons(i)
    examples=sum(groups,[])
    offsets=(0,512,1024)
    draws=random.Random(seed)
    blocks=[]
    for _ in range(EPOCH):
        blocks.append([base+draws.randrange(len(chunk))
                       for chunk,base,n in zip(groups,offsets,(16,8,8),strict=True)for _ in range(n)])
    return examples,blocks


def sensory(s,examples):
    text=[v[0]for v in examples]
    s.mem={}
    width=max(len(s.parse(q))for q in text)
    sight=[dc.features(s.lines(text[j:j+64],width=width))for j in range(0,len(text),64)]
    x,valid=(torch.cat(v,0)for v in zip(*sight,strict=True))
    return x,valid,torch.tensor([q[1]for q in examples])


def identify(signal,table):
    return 12.*(F.normalize(signal,dim=-1)@F.normalize(table,dim=-1).T)


def update(net,opt,cache,labels,ids):
    x,valid,target=(q[ids]for q in cache)
    assert (target[:16]>=0).all()and (target[16:]<0).all()
    opt.zero_grad(set_to_none=True)
    pulse,level=net(x,valid)
    logits=identify(pulse[:16],labels)
    cue=target[:16]
    events=F.cross_entropy(logits,cue)
    align=F.mse_loss(pulse[:16],labels[cue])
    brake=F.binary_cross_entropy_with_logits(level[:,0],target.ge(0).float())
    loss=events+.5*align+brake
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,foreach=False,error_if_nonfinite=True)
    step=[float(v.detach())for v in (loss,events,align,brake,norm)]
    assert all(map(math.isfinite,step))
    opt.step()
    return dict(loss=step,released=int((level[:16]>=0).sum()),extra=int((level[16:]>=0).sum()),
                hit=int((logits.argmax(1)==cue).sum()))


def train(home,i,phase):
    assert phase in ("pre","fit")
    t=time.monotonic()
    d=where(home,i)
    d.mkdir(parents=True,exist_ok=True)
    info=register(i)
    early=phase=="pre"
    path=d/(phase+".json")
    if path.exists():
        doc=read(path)
        assert doc["cfg"]["base"]==info
        checkpoint(d,100 if early else EPOCH,doc["cfg"],doc["mark"])
        return
    temps=[guard(home)]
    actor=studio.load_model(home,i,"mixed")
    assert fingerprint(actor.net.state_dict())==info["writer"]
    skin=actor.surface
    del actor
    examples,draw=sample(i,info["seed"])
    cache=sensory(skin,examples)
    y=signs()
    torch.manual_seed(info["seed"])
    net=dc.Purpose()
    opt=torch.optim.Adam(net.parameters(),lr=info["lr"],foreach=False)
    cfg=dict(base=info,course=pin(examples),draw=pin(draw),contacts=fingerprint(cache),skin=surface_id(skin),
             engine=str(torch.__version__),first=fingerprint(net.state_dict()))
    if early:
        tape=[]
    else:
        before=read(d/"pre.json")
        assert before["cfg"]==cfg and len(before["rows"])==110
        state=checkpoint(d,100,cfg,before["mark"])
        tape=before["rows"][:100]
        assert state["log"]==pin(tape)
        net.load_state_dict(state["net"])
        opt.load_state_dict(state["opt"])
    for j in range(len(tape)+1,(110 if early else EPOCH)+1):
        row=update(net,opt,cache,y,torch.tensor(draw[j-1]))
        row.update(step=j)
        if j==1 or j==EPOCH or 100<=j<=110:
            row.update(model=fingerprint(net.state_dict()),optim=fingerprint(opt.state_dict()))
        if j==1:assert all(p.grad is not None and p.grad.abs().sum()>0 for p in net.parameters())
        if not early and j<=110:assert row==before["rows"][j-1]
        if j%320==0:
            temps.append(guard(home))
            assert time.monotonic()-t<3600
        tape.append(row)
        if j in (100,EPOCH):
            mark=snapshot(d,j,dict(step=j,net=net.state_dict(),opt=opt.state_dict(),log=pin(tape),cfg=cfg))
    elapsed=time.monotonic()-t
    assert elapsed<3600
    save(path,dict(cfg=cfg,rows=tape,mark=mark,elapsed=elapsed,peak=max(temps),replay=0 if early else 10))
    print("DISTAFF",i,phase,len(tape),round(elapsed,2),mark["hash"][:16],flush=True)


def restore(home,i,surface,device="cpu"):
    d=where(home,i)
    pre,doc=[read(d/(q+".json"))for q in ("pre","fit")]
    cfg=doc["cfg"]
    assert pre["cfg"]==cfg and cfg["base"]==register(i)
    assert pre["rows"]==doc["rows"][:110]and len(doc["rows"])==EPOCH and doc["replay"]==10
    assert cfg["skin"]==surface_id(surface)
    assert cfg["engine"].split("+")[0]==str(torch.__version__).split("+")[0]
    for k,n in ((pre,100),(doc,EPOCH)):
        state=checkpoint(d,n,cfg,k["mark"])
        assert pin(k["rows"][:n])==state["log"]
        assert fingerprint(state["net"])==k["rows"][n-1]["model"]
    model=dc.Purpose()
    model.load_state_dict(state["net"])
    return model.eval().requires_grad_(False).to(device),doc


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    root=Path(sys.argv[1])
    for label in sys.argv[3:]:
        if sys.argv[2]=="check":
            i=int(label)
            examples,draw=sample(i,register(i)["seed"])
            print(i,pin(examples)[:16],len(examples),len(draw))
        else:train(root,int(label),sys.argv[2])
