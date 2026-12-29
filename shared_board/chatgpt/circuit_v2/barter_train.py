"""BARTER. Restore identical parents and fold the restricted updates into the ordinary circuit."""
from pathlib import Path
from unittest.mock import patch
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import barter_intake as feed
import barter_teach as teach
import barter_exam as fresh
import worksheet_run as w
from barter_intake import study,folder,torch,setup,verify,fingerprint,sha,identity,pin,save,STEPS,t,hear
from pairwork_train import continuing, reference, device, WORDS, store,restore,accel,read_phase
from pairwork_teach import fold, ADJUST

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
    assert fresh.audit()==feed.STAMP and exam.audit()==STAMP
    return pin([feed.start.code(),feed.STAMP,STAMP]+[sha(Path(src.__file__))for src in
               (feed,fresh,teach,study,sys.modules[__name__])])


def budget(d,timer,reserve=0,gpu=False):
    assert sum(p.stat().st_size for p in d.parent.rglob("*")if p.is_file())+reserve<160*2**20
    return w.fit.budget(d,timer,reserve,gpu)


def source(h,i):
    cache=verify(folder(h,i)/"cache.json")
    assert cache["engine"]==device.CPU
    cfg=cache["cfg"]
    assert cfg["course"]==feed.PINS[i-1] and cfg["interface"]==feed.start.code()
    return cfg


def blueprint(h,i,a,part,signature,src):
    cfg=source(h,i)
    assert feed.settings(h,i,src)==cfg
    return dict(seed=i,arm=a,parent=src["model"],pack=src["fit"],source=cfg,
          checkpoint=sha(folder(h,i)/"cache.json"),training=code(),basis=signature,previous=src["training"],
          first=fingerprint(part.state_dict()),rank=study.RANK,site=teach.DEPTH,update=teach.low.RANK,
          weights=list(teach.MIX),adjust=ADJUST,extra=sum(v.numel()for v in part[-1].parameters()),
          rates=list(teach.RATES),loss=[1.,.35,.70,.10],steps=STEPS,total=52775357)


def onset(z):
    (raw,_,scores),terms,*_=z
    begin=terms[2]
    return tuple(torch.stack([v[begin].argmax(1)for v in (raw,scores)],1).tolist())


def unhinted(actor,events):
    with t.sim.model.routed(actor.author.net,"slow"),hear.cell.linked(actor,"coupled"):
        lines=[]
        for e in events:
            history=e["history"]
            reply,m=w.free(actor.author,history[0][0],None,32)
            block=[(0,reply["solo"][0],reply["attempt"][0])]
            if reply["ids"]==[3]:
                # Check a role and a quantity on one native free history.
                for k in (1,5):
                    z,_=w.free(actor.author,history[k][0],m,32)
                    block.append((k,z["solo"][0],z["attempt"][0]))
            lines.append(block)
    return lines


def transcript(block,serial):
    if serial:return torch.tensor(onset(block[0])).view(4,9,2)
    return torch.cat((torch.tensor(onset(block[0])).view(4,1,2),
                      torch.tensor(onset(block[1])).view(4,8,2)),1)


def control(net,sample,tuition):
    _,_,payload,idx,_=sample
    outputs,_,capture=teach.course(net,tuition,payload,idx,False)
    for z in outputs:
        (_,choice,_),inputs,*_=z
        strict=teach.exact(net.treadle,*inputs)
        assert torch.equal(choice.argmax(1),strict.argmax(1))
    initial=transcript(outputs,tuition.arm=="serial")
    if capture:
        assert capture["start"].shape==(32,640)
        # Change only answer pieces after the beginning of a branch.
        first,later=payload
        altered=[v.clone() for v in later]
        x=altered[0]
        mask=x.eq(2).long().cumsum(1).ge(1)&x.ge(8)
        assert mask.any()
        x[mask]=201
        # Mask and length unchanged. No sibling target or auxiliary flag in forward.
        altered[1][altered[1]>=0]=59
        altered[2][altered[2]>=0]=3
        recheck,_,after=teach.course(net,tuition,(first,altered),idx,False)
        assert torch.equal(capture["start"],after["start"])
        assert torch.equal(initial,transcript(recheck,False))
        assert not torch.equal(outputs[-1][0][0],recheck[-1][0][0])
        if tuition.arm in ("swap","random"):
            same=teach.course(net,teach.Tuition(1,"fork"),payload,idx,False)[0]
            assert torch.equal(initial[:,:7],transcript(same,False)[:,:7])
            assert capture["change"].norm()>0
    return initial,fingerprint(tuple(z[0]for z in outputs))


@torch.no_grad()
def calibration(h,i,a,actor,src,sample):
    net=actor.author.net
    previous=reference(h,i,actor)
    events=study.lesson(i,1)
    single=unhinted(actor,events)
    assert identity(actor)==src["model"] and sum(v.numel()for v in net.parameters())==WORDS
    assert hear.lab.TOTAL==52775357
    initial,score=control(net,sample,teach.Tuition(i,a))
    tests=0
    for k,block in enumerate(single):
        for n,u,v in block:
            if a=="serial" and n>1:continue
            assert initial[k,n].tolist()==[u,v],(k,n,u,v,initial[k,n])
            tests+=1
    assert tests>=4
    part,sig=teach.attach(net,i,a)
    cfg=blueprint(h,i,a,part,sig,src)
    same,stamp=control(net,sample,part[-1])
    assert torch.equal(initial,same)and score==stamp
    basis=part[-1].check()
    fold(net)
    assert identity(actor)==src["model"]
    return dict(cfg=cfg,parity=dict(previous=previous,correct=tests,first=pin(single),
            projected=stamp,basis=basis,causal=a!="serial",neutral=True))


def check(h,i,a):
    timer=time.monotonic()
    d=workspace(h,i,a)
    budget(d,timer)
    actor,src=continuing(h,i)
    sample=next(feed.batches(h,i,source(h,i),a))
    row=calibration(h,i,a,actor,src,sample)
    if a!="fork":
        other=verify(workspace(h,i,"fork")/"check.json")["cfg"]
        assert other==dict(row["cfg"],arm="fork",first=other["first"],extra=0)
    dest=d/"check.json"
    if not dest.exists():save(dest,dict(proof=row,digest=pin(row),seconds=time.monotonic()-timer))
    assert verify(dest)==row
    print("BARTER",i,a,"verified",row["parity"]["correct"],row["cfg"]["adjust"],row["cfg"]["extra"],flush=True)


def validate(d,actor,part,base):
    assert code()==base["training"]and part[-1].arm==base["arm"]
    assert sum(v.numel()for v in part.parameters())==ADJUST+base["extra"]
    assert all(torch.isfinite(v).all()for v in part.parameters())
    part[-1].check()
    net=actor.author.net
    assert {id(v)for v in part[:2].parameters()}=={id(v)for v in net.parameters()if v.requires_grad}
    fold(net)
    assert sum(v.numel()for v in net.parameters())==WORDS and base["total"]==hear.lab.TOTAL
    assert identity(actor)!=base["parent"]
    return identity(actor)


def train(h,i,phase,a):
    assert phase in ("pre","fit") and str(torch.__version__)==device.GPU
    start=time.monotonic()
    d=workspace(h,i,a)
    pre=phase=="pre"
    sourcecfg=source(h,i)
    expected=verify(d/"check.json")
    base=expected["cfg"]
    dest=d/(phase+".json")
    if dest.exists():
        read_phase(d,phase,base)
        return
    reserve=ADJUST*12+10*2**20
    torch.manual_seed(320717+i)
    torch.cuda.manual_seed_all(320717+i)
    temps=[budget(d,start,reserve,True)]
    # Verify the source pack under the CPU and local GPU-library interpreters.
    with patch.object(device.lab,"proof",device.transport):
        actor,src=continuing(h,i)
        assert calibration(h,i,a,actor,src,next(feed.batches(h,i,sourcecfg,a)))==expected
    net=actor.author.net
    for part0 in (net.writer,net.returning,net.treadle,net.relay):
        part0.to("cuda")
    part,sig=teach.attach(net,i,a)
    assert blueprint(h,i,a,part,sig,src)==base
    opt=torch.optim.Adam([dict(params=g.parameters(),lr=rate)
             for g,rate in zip(part,teach.RATES,strict=True)if any(True for _ in g.parameters())],foreach=False)
    accel.enable()
    if pre:
        tape=[]
    else:
        old=read_phase(d,"pre",base)
        tape=restore(d,part,base,100,opt)
        assert tape==old["tape"][:100] and len(tape)==100
    begin=time.monotonic()
    for j,row in enumerate(feed.batches(h,i,sourcecfg,a),1):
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
            print("BARTER",i,a,phase,j,round(item["cost"],4),item["hit_answer"],item["answer"],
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
    print("BARTER",i,a,phase,"verified",len(tape),author,rec["warm"],round(seconds,1),flush=True)


def active(h,i,a,diagnostic=False):
    d=workspace(h,i,a)
    actor,src=continuing(h,i)
    net=actor.author.net
    part,sig=teach.attach(net,i,a)
    cfg=blueprint(h,i,a,part,sig,src)
    check=verify(d/"check.json")
    assert check["cfg"]==cfg
    prior,final=[read_phase(d,k,cfg)for k in ("pre","fit")]
    assert prior["check"]==final["check"]==pin(check)
    assert prior["tape"]==final["tape"][:110] and final["replayed"]==10
    assert restore(d,part,cfg,STEPS)==final["tape"]
    author=validate(d,actor,part,cfg)
    assert author==final["author"]
    result=actor,dict(model=author,original=cfg["parent"],fit=final["mark"]["file"],training=pin(cfg))
    if diagnostic:return *result,part[-1].matrix().detach()
    return result


if __name__=="__main__":
    setup()
    args=sys.argv
    h,i,a,phase=Path(args[1]),int(args[2]),args[3],args[4]
    if phase=="check":check(h,i,a)
    elif phase=="restore":print("BARTER",i,a,active(h,i,a)[1]["model"])
    else:train(h,i,phase,a)
