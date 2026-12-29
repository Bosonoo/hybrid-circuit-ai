"""PAIRWORK. Two continuations of a single seed's frozen Balanced result."""
from pathlib import Path
from unittest.mock import patch
import sys, time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pairwork_intake as feed
import pairwork_teach as teach
import worksheet_run as w
import schoolroom_device as device
from pairwork_intake import study, folder, torch, setup, verify, fingerprint, sha, identity, pin, save, STEPS, t, hear
from streetcar_cell import WORDS
from worksheet_train import store, restore, accel, read_phase

STAMP=w.fit.STAMP
exam=w.exam
ARMS=study.ARMS


def workspace(h,i,a):
    assert a in ARMS
    d=folder(h,i)/a/"fit"
    assert d.resolve()==d
    d.mkdir(parents=True,exist_ok=True)
    return d


def code():
    assert exam.audit()==STAMP
    return pin([w.fit.code(),STAMP]+[sha(Path(src.__file__)) for src in
                (w,device,feed,study,teach,sys.modules[__name__])])


def budget(d,timer,reserve=0,gpu=False):
    assert sum(p.stat().st_size for p in d.parent.rglob("*") if p.is_file())+reserve<170*2**20
    return w.fit.budget(d,timer,reserve,gpu)


def source(h,i,a):
    assert a in ARMS
    p=feed.base.folder(h,i) if a=="again" else folder(h,i)
    cache=verify(p/"cache.json")
    cfg=cache["cfg"]
    assert cfg["course"]==(feed.PINS if a=="early" else feed.base.PINS)[i-1]
    assert cfg["input"]==sha(Path(feed.base.__file__ if a=="again" else feed.__file__))
    assert cache["engine"]==device.CPU
    return p,cfg


def continuing(h,i):
    actor,src=w.fit.active(h,i,"balanced")
    previous=verify(w.room(h,i,"balanced")/"model.json")
    assert previous["engine"]==device.CPU and previous["runner"]==sha(Path(w.__file__))
    assert all(previous[k]==v for k,v in src.items())
    assert src["model"]==identity(actor) and src["model"]!=src["original"]
    return actor,src


def blueprint(h,i,a,part,signature,src):
    home,course=source(h,i,a)
    assert src["original"]==course["parent"]
    return dict(seed=i,arm=a,parent=src["model"],pack=src["fit"],source=course,
                checkpoint=sha(home/"cache.json"),training=code(),basis=signature,
                previous=src["training"],first=fingerprint(part.state_dict()),rank=teach.RANK,
                weights=[.25]*4,adjust=teach.ADJUST,rates=list(teach.RATES),
                loss=[1.,.35,.7],steps=STEPS,total=52775357)


@torch.no_grad()
def reference(h,i,actor):
    # The three branch choices below never enter one another.
    directory=w.room(h,i,"balanced")
    cfg=verify(directory/"model.json")
    r=exam.problem("familiar",0,0)
    first=w.look(directory,cfg,r,"exam")
    expected=first["proof"]["data"]["log"]
    with t.sim.model.routed(actor.author.net,"slow"),hear.cell.linked(actor,"coupled"):
        silent,state=w.free(actor.author,r["questions"][0],None,32)
        assert silent==expected["silent"]
        for tag,text in zip(exam.KEYS,r["questions"][1:],strict=True):
            reply,_=w.free(actor.author,text,state,32)
            assert reply==expected[tag]
    return first["digest"]


@torch.no_grad()
def calibration(h,i,a,actor,src,sample):
    net=actor.author.net
    previous=reference(h,i,actor)
    contacts=study.lesson(i,1,a)
    single=[]
    with t.sim.model.routed(net,"slow"),hear.cell.linked(actor,"coupled"):
        for u in contacts:
            z,_,_=hear.earlier.runline(actor.author,u[0][0],None)
            single.append((z["base"][0],z["raw"][0]))
    assert identity(actor)==src["model"] and sum(v.numel() for v in net.parameters())==WORDS
    assert hear.lab.TOTAL==52775357
    data=sample[1:-1]
    (raw,choice,scores),inputs,_,(row,idx,position,_,_)=teach.forward(net,data,False)
    first=inputs[2]&position.eq(0)
    observed=list(zip(raw[first].argmax(1).tolist(),scores[first].argmax(1).tolist(),strict=True))
    assert observed==single and len(single)==8,(observed,single)
    serial=teach.exact(net.treadle,*inputs)
    assert torch.equal(serial[inputs[2]].argmax(1),choice[inputs[2]].argmax(1))
    alt=[v.clone()for v in data]
    later=torch.arange(alt[0].size(1))[None]>idx[first,None]
    alt[0][later&alt[0].ge(8)]=201
    for v in alt[4:]:
        v[:,1:]=v[:,1:].roll(1,0)
    (raw2,_,scores2),_,_,_=teach.forward(net,alt,False)
    assert torch.equal(raw[first],raw2[first]) and torch.equal(scores[first],scores2[first])
    assert not torch.equal(raw,raw2)
    part,sig=teach.attach(net,i)
    cfg=blueprint(h,i,a,part,sig,src)
    (raw3,choice3,scores3),_,_,_=teach.forward(net,data,False)
    assert all(torch.equal(x,y)for x,y in ((raw,raw3),(choice,choice3),(scores,scores3)))
    teach.fold(net)
    assert identity(actor)==src["model"]
    return dict(cfg=cfg,parity=dict(previous=previous,correct=len(single),first=pin(single),
            projected=fingerprint(scores),raw=fingerprint(raw),causal=True,neutral=True))


def check(h,i,a):
    timer=time.monotonic()
    d=workspace(h,i,a)
    budget(d,timer)
    actor,src=continuing(h,i)
    row=calibration(h,i,a,actor,src,next(feed.batches(*source(h,i,a))))
    if a=="early":
        other=verify(workspace(h,i,"again")/"check.json")["cfg"]
        assert other==dict(row["cfg"],arm="again",source=other["source"],checkpoint=other["checkpoint"])
    dest=d/"check.json"
    if not dest.exists():
        save(dest,dict(proof=row,digest=pin(row),seconds=time.monotonic()-timer))
    assert verify(dest)==row
    print("PAIRWORK",i,a,"verified unmodified behavior",row["parity"]["correct"],row["cfg"]["adjust"],flush=True)


def validate(d,actor,part,base):
    assert code()==base["training"]
    assert sum(v.numel()for v in part.parameters())==teach.ADJUST
    assert all(torch.isfinite(v).all() for v in part.parameters())
    net=actor.author.net
    assert {id(v)for v in part.parameters()}=={id(v)for v in net.parameters()if v.requires_grad}
    teach.fold(net)
    assert sum(v.numel()for v in net.parameters())==WORDS and base["total"]==hear.lab.TOTAL
    assert identity(actor)!=base["parent"]
    return identity(actor)


def train(h,i,phase,a):
    assert phase in ("pre","fit") and str(torch.__version__)==device.GPU
    start=time.monotonic()
    d=workspace(h,i,a)
    pre=phase=="pre"
    home,sourcecfg=source(h,i,a)
    expected=verify(d/"check.json")
    base=expected["cfg"]
    dest=d/(phase+".json")
    if dest.exists():
        read_phase(d,phase,base)
        return
    reserve=teach.ADJUST*12+10*2**20
    torch.manual_seed(320717+i)
    torch.cuda.manual_seed_all(320717+i)
    temps=[budget(d,start,reserve,True)]
    # Verify the source pack under the CPU and local GPU-library interpreters.
    with patch.object(device.lab,"proof",device.transport):
        actor,src=continuing(h,i)
        assert calibration(h,i,a,actor,src,next(feed.batches(home,sourcecfg)))==expected
    net=actor.author.net
    for part0 in (net.writer,net.returning,net.treadle,net.relay):
        part0.to("cuda")
    part,sig=teach.attach(net,i)
    assert blueprint(h,i,a,part,sig,src)==base
    opt=torch.optim.Adam([dict(params=g.parameters(),lr=rate)
             for g,rate in zip(part,teach.RATES,strict=True)],foreach=False)
    accel.enable()
    if pre:
        tape=[]
    else:
        old=read_phase(d,"pre",base)
        tape=restore(d,part,base,100,opt)
        assert tape==old["tape"][:100] and len(tape)==100
    begin=time.monotonic()
    for j,row in enumerate(feed.batches(home,sourcecfg),1):
        if j<=len(tape):
            assert tape[j-1]["sample"]==row[0]
            continue
        item=teach.step(net,part,opt,row,j)
        assert len(tape)==j-1 and item["sample"]==row[0]
        tape.append(item)
        if not pre and j<=110:
            assert item==old["tape"][j-1],(j,[k for k in item if item[k]!=old["tape"][j-1][k]])
        if j in (1,10,100,110) or j%32==0:
            temps.append(budget(d,start,reserve,True))
            print("PAIRWORK",i,a,phase,j,round(item["cost"],4),item["written"],item["chat"],
                  item["began"],item["starts"],round(time.monotonic()-begin,1),temps[-1],flush=True)
        if j==100:
            mark=store(d,part,opt,base,tape)
            reserve=0
        if pre and j==110:break
    seconds=time.monotonic()-begin
    assert len(tape)==(110 if pre else STEPS)
    if not pre:
        assert tape[:110]==old["tape"]
        budget(d,start,reserve,True)
        mark=store(d,part,opt,base,tape)
    author=validate(d,actor,part,base)
    temps.append(budget(d,start,0,True))
    rec=dict(cfg=base,tape=tape,mark=mark,peak=torch.cuda.max_memory_allocated(),check=pin(expected),
             warm=max(temps),replayed=0 if pre else 10,seconds=seconds,engine=str(torch.__version__),author=author)
    save(dest,dict(proof=rec,digest=pin(rec),seconds=time.monotonic()-start))
    assert read_phase(d,phase,base)==rec
    print("PAIRWORK",i,a,phase,"verified",len(tape),author,rec["warm"],round(seconds,1),flush=True)


def active(h,i,a):
    d=workspace(h,i,a)
    actor,src=continuing(h,i)
    net=actor.author.net
    part,sig=teach.attach(net,i)
    cfg=blueprint(h,i,a,part,sig,src)
    check=verify(d/"check.json")
    assert check["cfg"]==cfg
    prior,final=[read_phase(d,k,cfg)for k in ("pre","fit")]
    assert prior["check"]==final["check"]==pin(check)
    assert prior["tape"]==final["tape"][:110] and final["replayed"]==10
    assert restore(d,part,cfg,STEPS)==final["tape"]
    author=validate(d,actor,part,cfg)
    assert author==final["author"]
    return actor,dict(model=author,original=cfg["parent"],fit=final["mark"]["file"],training=pin(cfg))


if __name__=="__main__":
    setup()
    args=sys.argv
    h,i,a,phase=Path(args[1]),int(args[2]),args[3],args[4]
    if phase=="check":check(h,i,a)
    elif phase=="restore":print("PAIRWORK",i,a,active(h,i,a)[1]["model"])
    else:train(h,i,phase,a)
