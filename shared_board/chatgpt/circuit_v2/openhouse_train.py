"""OPENHOUSE. Full-depth writer lessons. Local private checkpoint, restart in a separate process."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import openhouse_intake as feed
import openhouse_teach as teach
from openhouse_intake import (t,torch,setup,STEPS,verify,folder,get_parent,batches,
                              pin,identity,fingerprint,hear,sha,save)
from brocade_train import store,restore,accel
from worldschool_clock import guard as temperature


def workspace(h,i):
    d=folder(h,i)/"fit"
    assert d.resolve()==d
    d.mkdir(exist_ok=True)
    return d


def code():
    files=(__file__,teach.__file__,feed.__file__,feed.course.__file__,
           teach.u.__file__,teach.recent.__file__,teach.edge.__file__,hear.cell.__file__)
    return pin([sha(Path(p))for p in files])


def budget(d,t0,reserve=0,gpu=False):
    assert time.monotonic()-t0<3600
    assert shutil.disk_usage(d).free>17*2**30+reserve+16*2**20
    used=sum(p.stat().st_size for p in d.parent.rglob("*")if p.is_file())
    assert used+reserve+2**20<1536*2**20
    if gpu:
        assert torch.cuda.max_memory_allocated()<6.5*2**30
        return temperature(d)


@torch.no_grad()
def calibration(h,i,d,model,cfg,sample):
    # Recreate a scored, independent free visit before changing the incumbent.
    n=t.CAL
    old=[hear.lab.sealed(hear.path(hear.folder(h,i),"coupled",n,s))for s in ("exam","repeat")]
    rec,=[r for r in hear.rows("records","intermission")if r["seed"]==i and r["arm"]=="coupled"and r["n"]==n]
    assert old[0]["digest"]==rec["digest"] and old[0]["proof"]==old[1]["proof"]
    expected=old[0]["proof"]["data"]["history"]
    actor=model.author
    net=actor.net
    group=feed.course.contacts(i,1)
    check=[]
    with t.sim.model.routed(net,"slow"),hear.cell.linked(model,"coupled"):
        commands=[text for _,text in hear.deck(i)[n]["turns"]]
        assert t.history(actor,commands)["log"]==expected
        for u in group:
            z,_,_=hear.earlier.runline(actor,u[0][0],None)
            check.append((z["base"][0],z["raw"][0]))
    assert identity(model)==cfg["parent"]
    # Compare the first free output against the batched teacher path before any label.
    (raw,choice,scores),inputs,signals,(a,b,j,labels,route)=teach.forward(net,sample[1:],False)
    first=inputs[2]&j.eq(0)
    observed=list(zip(raw[first].argmax(1).tolist(),scores[first].argmax(1).tolist(),strict=True))
    assert observed==check and len(check)==feed.N,(observed,check)
    serial=teach.exact(net.treadle,*inputs)
    assert torch.equal(serial[inputs[2]].argmax(1),choice[inputs[2]].argmax(1))
    # Change the future token identities and the later frozen evidence. The first
    # emission must remain unchanged even though the continuation is different.
    alt=[v.clone()for v in sample[1:]]
    x=alt[0]
    idx=torch.arange(x.size(1))[None]>b[first,None]
    x[idx&x.ge(8)]=201
    for v in alt[4:]:v[:,1:]=v[:,1:].roll(1,0)
    (raw2,choice2,scores2),_,_,_=teach.forward(net,alt,False)
    assert torch.equal(raw[first],raw2[first]) and torch.equal(scores[first],scores2[first])
    assert not torch.equal(raw,raw2)
    return dict(previous=rec["digest"],correct=len(check),first=pin(check),
                projected=fingerprint(scores),raw=fingerprint(raw),causal=True)


def config(d,net,part,cfg):
    return dict(source=cfg,training=code(),first=fingerprint(part.state_dict()),
           frozen=teach.fixed(net,part),adjust=teach.ADJUST,checkpoint=sha(d.parent/"cache.json"),
           rates=list(teach.RATES),loss=[1.,.35,.7],steps=STEPS,total=52775357)


def validate(d,net,part,base):
    assert sum(p.numel()for p in part.parameters())==base["adjust"]==teach.ADJUST
    assert teach.fixed(net,part)==base["frozen"]
    assert sha(d.parent/"cache.json")==base["checkpoint"] and code()==base["training"]


def read_phase(d,name,cfg):
    rec=verify(d/(name+".json"))
    assert rec["cfg"]==cfg and len(rec["tape"])==(110 if name=="pre"else STEPS)
    n=rec["mark"]["at"]
    assert n==(100 if name=="pre"else STEPS)
    assert rec["mark"]["file"]==sha(d/f"step{n}.pt")
    assert rec["mark"]["model"]==rec["tape"][n-1]["model"]
    assert rec["mark"]["rows"]==pin(rec["tape"][:n])
    return rec


def check(h,i):
    d=workspace(h,i)
    t0=time.monotonic()
    budget(d,t0)
    model,cfg=get_parent(h,i)
    net=model.author.net
    part=teach.trainable(net)
    content=config(d,net,part,cfg)
    sample=next(batches(d.parent,cfg))
    measurements=calibration(h,i,d,model,cfg,sample)
    validate(d,net,part,content)
    assert identity(model)==cfg["parent"]
    record=dict(cfg=content,parity=measurements)
    target=d/"check.json"
    if not target.exists():save(target,dict(proof=record,digest=pin(record),seconds=time.monotonic()-t0))
    assert verify(target)==record
    print("OPENHOUSE",i,"calibration",measurements["correct"],measurements["raw"],teach.ADJUST,flush=True)


def train(h,i,phase):
    assert phase in ("pre","fit")
    t0=time.monotonic()
    d=workspace(h,i)
    z=verify(d/"check.json")
    pre=phase=="pre"
    target=d/(phase+".json")
    if target.exists():
        read_phase(d,phase,z["cfg"])
        return
    reserve=teach.ADJUST*12+10*2**20
    torch.manual_seed(823130+i)
    torch.cuda.manual_seed_all(823130+i)
    temperature_log=[budget(d,t0,reserve,True)]
    model,cfg=get_parent(h,i)
    net=model.author.net
    part=teach.trainable(net)
    base=config(d,net,part,cfg)
    assert z["cfg"]==base and z["parity"]["causal"]
    # These four components are the only ones after the fixed owner-side currents.
    for component in (net.writer,net.returning,net.treadle,net.relay):
        component.to("cuda")
    part=teach.trainable(net)
    part.requires_grad_(True)
    assert sum(p.numel()for p in net.parameters()if p.requires_grad)==teach.ADJUST
    assert not net.writer.embedding.weight.requires_grad
    assert not any(p.requires_grad for p in net.writer.goal.filter.parameters())
    assert fingerprint(part.state_dict())==base["first"]
    opt=torch.optim.Adam([dict(params=g.parameters(),lr=rate)
            for g,rate in zip(part,teach.RATES,strict=True)],foreach=False)
    accel.enable()
    if pre:
        tape=[]
    else:
        old=read_phase(d,"pre",base)
        tape=restore(d,part,base,100,opt)
        assert tape==old["tape"][:100] and len(tape)==100
    start=time.monotonic()
    for j,row in enumerate(batches(d.parent,cfg),1):
        if j<=len(tape):
            assert tape[j-1]["sample"]==row[0]
            continue
        item=teach.step(net,part,opt,row,j)
        assert len(tape)==j-1 and item["sample"]==row[0]
        tape.append(item)
        if not pre and j<=110:
            assert item==old["tape"][j-1],(j,[k for k in item if item[k]!=old["tape"][j-1][k]])
        if j in (1,10,100,110) or j%32==0:
            temperature_log.append(budget(d,t0,reserve,True))
            print("OPENHOUSE",i,phase,j,round(item["cost"],4),item["written"],item["chat"],
                  item["began"],item["starts"],round(time.monotonic()-start,1),temperature_log[-1],flush=True)
        if j==100:
            mark=store(d,part,opt,base,tape)
            reserve=0
        if pre and j==110:break
    seconds=time.monotonic()-start
    assert len(tape)==(110 if pre else STEPS)
    validate(d,net,part,base)
    if not pre:
        budget(d,t0,reserve,True)
        assert tape[:110]==old["tape"]
        mark=store(d,part,opt,base,tape)
    temperature_log.append(budget(d,t0,0,True))
    rec=dict(cfg=base,tape=tape,mark=mark,peak=torch.cuda.max_memory_allocated(),
             warm=max(temperature_log),replayed=0 if pre else 10,seconds=seconds,engine=str(torch.__version__))
    save(target,dict(proof=rec,digest=pin(rec),seconds=time.monotonic()-t0))
    assert read_phase(d,phase,base)==rec
    print("OPENHOUSE",i,phase,"verified",len(tape),mark["model"],rec["warm"],round(seconds,1),flush=True)


def active(h,i,a):
    assert a in ("parent","pupil")
    d=workspace(h,i)
    model,cfg=get_parent(h,i)
    net=model.author.net
    part=teach.trainable(net)
    base=config(d,net,part,cfg)
    assert verify(d/"check.json")["cfg"]==base
    digest=cfg["pack"]
    if a=="pupil":
        prior,final=[read_phase(d,k,base)for k in ("pre","fit")]
        assert prior["tape"]==final["tape"][:110] and final["replayed"]==10
        assert restore(d,part,base,STEPS)==final["tape"]
        digest=final["mark"]["file"]
        assert identity(model)!=cfg["parent"]
    validate(d,net,part,base)
    assert not any(v.requires_grad for v in net.parameters())
    return model,dict(model=identity(model),original=cfg["parent"],fit=digest,training=pin(base))


if __name__=="__main__":
    setup()
    phase=sys.argv[2]
    if phase=="check":check(Path(sys.argv[1]),int(sys.argv[3]))
    else:train(Path(sys.argv[1]),int(sys.argv[3]),phase)
