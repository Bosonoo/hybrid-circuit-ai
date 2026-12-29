"""HANDRAIL. Preserve correct practice choices while learning incompatible selection phrases."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import dialect_fit as course
from dialect_fit import (prior,previous,pin,DECK,EXTRA,Floor,torch,sha,fingerprint,read,save,
                    checkpoint,cell,snapshot,stream,setup,PARAMS,case,TEST)
from torch.nn import functional as F
ROOT="v2handrail29"
ARMS=("review","blend","anchor")
MODES=("direct","original","close",*ARMS)
BASE=4096
STEPS=2048
assert BASE==prior.STEPS and PARAMS==7047


def code():
    return dict(parent=pin(course.code()),fit=sha(Path(__file__)))


def place(h,i,a=""):
    assert h.is_dir()and h.resolve()==h and i in (1,2,3)and a in ("",*ARMS)
    d=h/ROOT/str(i)/a
    assert d==d.resolve()and not any((q/".git").exists()for q in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def guard(h,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(h).free>17*2**30
    assert sum(p.stat().st_size for p in (h/ROOT).rglob("*")if p.is_file())<2**31


def parent(h,i):
    model,old=prior.load(h,i,"close")
    c=checkpoint(prior.place(h,i,"close"),BASE,old["cfg"],old["mark"])
    assert old["cfg"]["lr"]==.004 and c["log"]==pin(old["rows"])
    assert fingerprint(c["net"])==old["rows"][-1]["writer"]==fingerprint(model.state_dict())
    assert fingerprint(c["opt"])==old["rows"][-1]["optimizer"]
    return model,old,c


def order(i,arm):
    assert arm in ARMS
    for k,b in enumerate(stream(i)*2):
        study=("keep","retain")[((k//256)+(k//1024))%2]
        yield b,(k//128)%2,"review"if arm=="review"else study


def source(i):
    return {"review":[case.old.extra(i,k)for k in range(128)],
            **{x:case.lesson(i,x)for x in ("keep","retain")}}


def exposure(i,arm):
    schedule=list(order(i,arm))
    assert len(schedule)==STEPS
    assert {x:schedule.count(x)for x in set(schedule)}=={
            (k,p,m):8 if arm=="review"else 4 for k in range(128)for p in range(2)
            for m in (("review",)if arm=="review"else("keep","retain"))}
    return pin(schedule)


@torch.no_grad()
def revised(floor,h,i,t,original):
    # Keep just the changed rows of the two variants. Prior logits are detached at the point
    # of supervision. No frozen teacher, contrast group or training text enters a later test.
    bundle={}
    lookup=source(i)
    for k,((old,views),batch)in enumerate(zip(original,case.old.learning(i)[0],strict=True)):
        memory=floor.deposit([x[0]for x in batch])[-1].repeat_interleave(4,0)
        for flip in (0,1):
            (u0,_,valid),y0=views[1+flip]
            for key,deck in lookup.items():
                statements=case.messages(deck[k],k,True,flip)
                base=case.messages(lookup["review"][k],k,True,flip)
                words,y=zip(*statements,strict=True)
                keep=torch.tensor([a==b for a,b in zip(base,statements,strict=True)])
                assert torch.equal(keep,torch.tensor([key=="review"or j%4<2 or(8*k+j//4)%6!=5 for j in range(32)]))
                assert torch.equal(torch.tensor(y),y0)
                if key!="review":
                    obs,labels,_,_=previous.base.old.pack(floor,words,y,[-1]*32,memory)
                    assert torch.equal(labels,y0)and torch.equal(obs[2],valid)
                    assert torch.equal(obs[0][keep],u0[keep])
                    change=obs[0][~keep].clone()
                else:change=u0[~keep].clone()
                pieces=sum(len(floor.surface.ids(w))for s in words for w in case.WORD.findall(s.lower()))
                bundle[k,flip,key]=(keep,change,pieces,pin(statements))
        if k%16==0:guard(h,t)
    assert floor.mark["weights"]==floor.digest()
    return bundle


def packet(base,bundle,k,flip,key):
    old,views=base[k]
    (v,r,visible),labels=views[flip+1]
    keep,change,pieces,stamp=bundle[k,flip,key]
    items=v.clone()
    items[~keep]=change
    return old,((items,r,visible),labels),keep,pieces,stamp


def penalty(prediction,reference,goal,mask):
    valid=reference.argmax(1).eq(goal)&mask
    assert not reference.requires_grad and prediction.size()==reference.size()
    teacher=F.softmax(reference/2.,1)
    approx=F.log_softmax(prediction/2.,1)
    # For the same complete set of actions the Boltzmann normalizer cancels.
    kl=4.*F.kl_div(approx,teacher,reduction="none").sum(1)
    return kl[valid].sum(),valid.sum()


def step(net,teacher,v,anchored,flip):
    old,fresh,keep,pieces,_=v
    predictions=[]
    def track(m,args,value):predictions.append(value[0])
    handle=net.register_forward_hook(track)
    try:loss,row=previous.combined(net,"balanced",(old,[None,fresh,fresh]),flip)
    finally:handle.remove()
    choices=0
    total=0
    for j,(q,b)in enumerate(zip(predictions,(old[flip],old[2],fresh),strict=True)):
        obs,y=b[:2]
        with torch.no_grad():expected=teacher(obs)[0]
        add,n=penalty(q,expected,y,keep if j==2 else torch.ones_like(y,dtype=torch.bool))
        total+=add;choices+=n
    assert choices.item()>=1
    anchor=total/choices
    objective=loss+anchor if anchored else loss
    row.update(preserved=int(choices),unchanged=int(keep.sum()),lexical=pieces,
              tension=round(float(anchor.detach())*1.e6),adjusted=round(float(objective.detach())*1.e6))
    return objective,row


def setup_for(h,i,a,bank):
    model,prior0,c=parent(h,i)
    cfg0=prior0["cfg"]
    schedule=list(order(i,a))
    features=pin([bank[k,p,s][3]for k,p,s in schedule])
    cfg=dict(seed=i,arm=a,code=code(),engine=str(torch.__version__),n=PARAMS,added=0,deck=DECK,
        exam=EXTRA,held=TEST,initial=cfg0["initial"],start=fingerprint(model.state_dict()),
        author=cfg0["author"],old=cfg0["old"],base=cfg0["base"],material=cfg0["material"],
        earlier=prior0["mark"]["file"],proof=pin(cfg0),practice=features,order=exposure(i,a),
        steps=STEPS,previous=BASE,pieces=cfg0["pieces"]//2,lr=.004,temp=2,penalty=int(a=="anchor"))
    return model,prior0,c,cfg


def fit(h,i,mode,a,material,bank,t):
    d=place(h,i,a)
    model,old,c,cfg=setup_for(h,i,a,bank)
    teacher,_,_=parent(h,i)
    teacher.eval().requires_grad_(False)
    dest=d/(mode+".json")
    pre=mode=="pre"
    if dest.exists():
        r=read(dest)
        assert cfg==r["cfg"]
        checkpoint(d,100 if pre else STEPS,cfg,r["mark"])
        return
    model.train().requires_grad_(True)
    opt=torch.optim.Adam(model.parameters(),lr=cfg["lr"],foreach=False)
    log=[]
    if not pre:
        early=read(d/"pre.json")
        assert early["cfg"]==cfg and len(early["rows"])==110
        c=checkpoint(d,100,cfg,early["mark"])
        log=early["rows"][:100]
        assert c["log"]==pin(log)
    model.load_state_dict(c["net"],strict=True)
    opt.load_state_dict(c["opt"])
    assert fingerprint(opt.state_dict())==(log if log else old["rows"])[-1]["optimizer"]
    schedule=list(order(i,a))
    begin=time.monotonic()
    for j in range(len(log)+1,111 if pre else STEPS+1):
        k,p,v=schedule[j-1]
        batch=packet(material,bank,k,p,v)
        opt.zero_grad(set_to_none=True)
        loss,row=step(model,teacher,batch,a=="anchor",p)
        if j==1:assert abs(row["tension"])<5
        assert loss.isfinite()
        loss.backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,foreach=False,error_if_nonfinite=True)
        opt.step()
        row.update(step=j,prior=BASE+j,batch=k,mirror=p,lesson=v,words=batch[-1],norm=round(float(norm)*1.e6))
        if 100<=j<=110 or j%128==0:
            row.update(model=fingerprint(model.state_dict()),optimizer=fingerprint(opt.state_dict()),
                       writer=fingerprint(model.state_dict()))
            guard(h,t)
        if not pre and j<=110:assert row==early["rows"][j-1]
        log.append(row)
        if j in (100,1024,STEPS):
            mark=snapshot(d,j,dict(step=j,cfg=cfg,net=model.state_dict(),opt=opt.state_dict(),log=pin(log)))
            if j==1024:mid=mark
        if j%512==0:
            print("HANDRAIL",i,a,j+BASE,sum(z["twins"]for z in log[-128:]),round(time.monotonic()-begin,1),flush=True)
    if not pre:
        assert sum(v["pieces"]+v["terms"]for v in log)==cfg["pieces"]
        assert pin([v["words"]for v in log])==cfg["practice"]
    assert fingerprint(material)==cfg["material"]and fingerprint(teacher.state_dict())==cfg["start"]
    save(dest,dict(cfg=cfg,rows=log,mark=mark,middle=None if pre else mid,
                   seconds=time.monotonic()-begin,replay=0 if pre else 10))


def load(h,i,a):
    d=place(h,i,a)
    x,y=[read(d/(s+".json"))for s in ("pre","fit")]
    net,old,_=parent(h,i)
    cfg=x["cfg"]
    assert cfg==y["cfg"]and cfg["seed"]==i and cfg["arm"]==a and cfg["code"]==code()
    assert cfg["start"]==fingerprint(net.state_dict())and cfg["engine"]==str(torch.__version__)
    assert cfg["order"]==exposure(i,a)and cfg["proof"]==pin(old["cfg"])and cfg["earlier"]==old["mark"]["file"]
    assert cfg["previous"]==BASE and cfg["steps"]==STEPS and cfg["lr"]==.004 and cfg["temp"]==2
    assert cfg["penalty"]==int(a=="anchor")and cfg["n"]==PARAMS and cfg["added"]==0
    assert cfg["held"]==TEST and cfg["practice"]==pin([v["words"]for v in y["rows"]])
    assert x["rows"]==y["rows"][:110]and len(y["rows"])==STEPS and y["replay"]==10
    for j,mark in ((100,x["mark"]),(1024,y["middle"]),(STEPS,y["mark"])):
        q=checkpoint(d,j,cfg,mark)
        assert q["log"]==pin(y["rows"][:j])and fingerprint(q["net"])==y["rows"][j-1]["writer"]
        assert fingerprint(q["opt"])==y["rows"][j-1]["optimizer"]
    net.load_state_dict(q["net"],strict=True)
    return net.eval().requires_grad_(False),y


def phase(h,out,i,mode):
    assert pin(case.manifest())==TEST and mode in ("pre","fit")
    t=time.monotonic()
    place(h,i)
    guard(h,t)
    floor=Floor(h,out,i)
    material,info=previous.packets(h,i,floor,t)
    ref=prior.load(h,i,"close")[1]
    assert all(ref["cfg"][k]==info[k]for k in ("material","initial","base","old","author","practice"))
    bank=revised(floor,h,i,t,material)
    for a in ARMS:fit(h,i,mode,a,material,bank,t)
    if mode=="fit":
        logs=[load(h,i,a)[1]["rows"]for a in ARMS]
        for name in ("batch","mirror","pieces","terms","active","more"):
            assert len({pin([r[name]for r in group])for group in logs})==1
        for name in ("lesson","words","lexical","preserved"):
            assert [r[name]for r in logs[1]]==[r[name]for r in logs[2]]
    guard(h,t)


if __name__=="__main__":
    setup()
    for k in sys.argv[4:]:phase(Path(sys.argv[1]),Path(sys.argv[2]),int(k),sys.argv[3])
