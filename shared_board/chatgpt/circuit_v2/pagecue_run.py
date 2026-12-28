"""PAGECUE. Two timings of the same internal format choice in one frozen author."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import yardarm_run as earlier
import pagecue_cell as final
import pagecue_cases as practice
from pagecue_cases import ARMS,prepare
from yardarm_run import (base,cell,torch,fit,read,sha,pin,save,fingerprint,rows,visit,
       order,observed,calibrate,deck,LIMIT,example,FIX,PANEL,FORMS,ask,LAYOUT,PRACTICE,train,style)
ROOT="v2pagecue29"
LESSON="cf2decd0560ce5fd1773b2be76914080b59bdfe5e323241745f68b4ce06b12e9"


def code():
    return dict(parent=pin(earlier.code()),projection=sha(Path(final.__file__)),
                lesson=sha(Path(practice.__file__)),run=sha(Path(__file__)))


def place(h,i):
    d=h/ROOT/str(i)
    assert d==d.resolve()and h.is_dir()and i in (1,2,3)
    assert not any((v/".git").exists()for v in (d,*d.parents))
    return d


def reference(h,i):
    d=earlier.place(h,i)
    x,y=[read(d/(p+".json"))for p in ("exam","repeat")]
    b,=[r for r in rows("runs","yardarm")if r["seed"]==i]
    z=x["proof"]
    assert z==y["proof"]and pin(z)==x["stamp"]==y["stamp"]==b["exam"]
    assert b["repeat"]==sha(d/"repeat.json")and z["cfg"]["code"]==earlier.code()
    return z


def ready(t,lines,old,d,net):
    words,_,valid=t.surface.lines(lines)
    dev=d[0].device
    x,mask=style.observe(t.net.threader,words.to(dev),valid.to(dev))
    prob=net(x,mask).softmax(1)
    if old is None:return None,torch.cat((prob,prob.new_zeros(len(lines),4)),dim=1)
    return style.apply(old,d,"forward",prob)


def speak(t,lines,old,axes,arm,net):
    after,levels=ready(t,lines,old,axes[0],net)
    with final.placed(t.clock,axes[1],arm,levels[:,:3])as record:
        reply,new=t.say(lines,after,limit=LIMIT)
    return reply,new,levels,record[0]


def training(t,rev,watch,axis,net):
    slots=prepare()
    assert pin(slots)==LESSON
    clock=t.clock
    start=clock.ticks
    states={};traces={}
    for j in order(range(4),rev):
        group=slots[12*j:12*j+12]
        state=None
        examples=[]
        for texts in zip(*(pair[0]for pair in group),strict=True):
            reply,state,_=earlier.say(t,list(texts),state,axis,net,"forward")
            examples.append(pin(reply))
        traces[str(j)]=pin(examples)
        frozen=fingerprint(state)
        for m in order(range(4),rev):
            lines=[u[1][m]for u in group]
            before,_=ready(t,lines,state,axis,net)
            clock.current.zero_()
            _,held=clock.advance([[1,*t.lex.ids(s),3]for s in lines],before[0])
            states[j,m]=final.measure((held,)).clone()
            assert frozen==fingerprint(state)
        watch()
    parts=torch.cat([torch.stack([states[k,l]for l in range(4)],1)for k in range(4)])
    axes=final.fit(parts)
    return axes,dict(states=fingerprint(parts),paths=fingerprint(axes),prefix=pin(traces),
              styles=[int(round(v[0].norm().item()*1.e6))for v in axes],
              signals=final.SIZE+1,calibration=clock.ticks-start)


def study(t,axes,control,net,rev,watch):
    signature=fingerprint(axes)
    result={}
    for k in order(range(4,8),rev):
        batch=deck()[12*k:12*k+12]
        block={}
        for arm in order(ARMS,rev):
            cache={():None}
            for p in order(PANEL,rev):
                src=control[str(k)][p]["forward"]
                messages=[visit(v,p)[0]for v in batch]
                prefix=[];old=[];added=[];key=()
                for line in zip(*(z[:-1]for z in messages),strict=True):
                    here=(*key,line)
                    if here not in cache:
                        before=cache[key][1]if key else None
                        cache[here]=speak(t,list(line),before,axes,arm,net)
                    reply,state,u,extra=cache[here]
                    prefix.append(reply);old.append(u);added.append(extra)
                    key=here
                start=fingerprint(state)
                answers={}
                for b in order(FORMS,rev):
                    request=[ask(v,b)for v in batch]
                    r,n,a,x=speak(t,request,state,axes,arm,net)
                    post=fingerprint(n)
                    last,q,f,y=speak(t,[v[7]for v in batch],n,axes,arm,net)
                    assert fingerprint(n)==post and fingerprint(state)==start
                    record=dict(output=r,follow=last,saved=post,end=fingerprint(q),
                                levels=observed(torch.stack((a,f),1)))
                    if arm=="forward":assert record==src["choices"][b],(k,p,b)
                    answers[b]=dict(**record,finals=observed(torch.stack((x,y),1)))
                    watch()
                trace=observed(torch.stack(old,1))
                if arm=="forward":
                    assert src["initial"]==start and src["prefix"]==prefix and src["trace"]==trace
                block.setdefault(p,{})[arm]=dict(prefix=prefix,initial=start,trace=trace,
                       choices=answers,earlier=observed(torch.stack(added,1)))
            print("PAGECUE",k,arm,t.clock.ticks,flush=True)
        result[str(k)]=block
    assert fingerprint(axes)==signature
    return result


@torch.no_grad()
def run(h,out,i,phase):
    assert phase in ("exam","repeat")and base.seal()==base.DECK and example.seal()==FIX
    rev=phase=="repeat"
    begin=time.monotonic()
    temps=[]
    def watch():
        assert time.monotonic()-begin<3600 and shutil.disk_usage(h).free>=17*2**30
        assert sum(v.stat().st_size for v in (h/ROOT).rglob("*")if v.is_file())<2**31
        temps.append(fit.guard(h,begin))
    watch()
    ref=reference(h,i)
    desc=ref["cfg"]
    source=earlier.source(h,i)
    parent,_=base.approved(h,i)
    assert source["cfg"]["parent"]==pin(parent)and desc["parent"]==pin(source)
    net,r=train.load(h,i,"plain")
    expected=fingerprint(net.state_dict())
    assert expected==desc["policy"]["plain"]and desc["training"]["plain"]==pin(r["cfg"])
    cfg=dict(seed=i,policy=expected,model=desc["model"],parent=pin(ref),code=code(),deck=FIX,
             practice=PRACTICE,lesson=LESSON,engine=str(torch.__version__))
    d=place(h,i)
    d.mkdir(parents=True,exist_ok=True)
    dest=d/(phase+".json")
    if dest.exists():
        z=read(dest)
        assert z["proof"]["cfg"]==cfg and z["stamp"]==pin(z["proof"])
        if rev:assert z["proof"]==read(d/"exam.json")["proof"]
        return
    t=cell.Writer(base.origin(h,out,i,parent,rev,watch),"register")
    seen=train.seen(t.net.threader,t.surface)
    assert all(seen[k]==r["cfg"][k]for k in seen)
    net=net.cuda()
    assert t.clock.layout==LAYOUT
    step=t.clock.ticks
    axis,summary=calibrate(t,rev,watch)
    assert summary==ref["practice"]
    axes,info=training(t,rev,watch,axis,net)
    warm=t.clock.ticks-step
    result=study(t,(axis,axes),ref["data"],net,rev,watch)
    assert expected==fingerprint(net.state_dict())and fingerprint(t.net.state_dict())==cfg["model"]
    z=dict(cfg=cfg,data=result,ticks=t.clock.ticks-step,warm=warm,contacts=summary,teaching=info)
    if rev:assert z==read(d/"exam.json")["proof"]
    watch()
    save(dest,dict(proof=z,stamp=pin(z),seconds=time.monotonic()-begin,
                  peak=torch.cuda.max_memory_allocated(),temp=max(temps)))
    print("PAGECUE",i,phase,pin(z)[:12],z["ticks"],round(time.monotonic()-begin,1),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for i in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),sys.argv[3])
