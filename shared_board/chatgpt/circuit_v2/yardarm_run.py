"""YARDARM. Free replies from the same author, including explicit refusals and requests for notes."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import upstage_run as parent
import yardarm_fit as train
import yardarm_cell as style
from upstage_run import (base,cell,torch,fit,read,sha,pin,save,fingerprint,rows,visit,order,observed,calibrate,
       deck,LIMIT,source,example,FIX,PANEL,FORMS,ask,LAYOUT,PRACTICE,tuition)
from yardarm_cases import TEST as ARMS
from yardarm_fit import place,ROOT


def code():
    return dict(parent=pin(parent.code()),training=pin(train.code()),run=sha(Path(__file__)))


def reference(h,i):
    d=parent.place(h,i)
    x,y=[read(d/(p+".json"))for p in ("exam","repeat")]
    check,=[v for v in rows("runs","upstage")if v["seed"]==i]
    z=x["proof"]
    assert z==y["proof"]and pin(z)==x["stamp"]==y["stamp"]==check["exam"]
    assert sha(d/"repeat.json")==check["repeat"]and z["cfg"]["code"]==parent.code()
    return z


def say(t,lines,state,axis,net,arm):
    words,_,valid=t.surface.lines(lines)
    dev=axis[0].device
    x,mask=style.observe(t.net.threader,words.to(dev),valid.to(dev))
    p=net(x,mask).softmax(1)
    if state is None:
        after=None
        telemetry=torch.cat((p,p.new_zeros(len(lines),4)),dim=1)
    else:after,telemetry=style.apply(state,axis,arm,p)
    reply,new=t.say(lines,after,limit=LIMIT)
    return reply,new,telemetry


def study(t,axis,control,models,rev,watch):
    results={}
    axis_hash=fingerprint(axis)
    for k in order(range(4,8),rev):
        b=deck()[12*k:12*k+12]
        block={}
        for arm in order(ARMS,rev):
            net=models["permuted"if arm=="shuffle"else "plain"]
            cache={():None}
            for p in order(PANEL,rev):
                source=control[str(k)][p]
                ref=source[{"off":"off","max":"immediate"}[arm]]if arm in ("off","max")else None
                req=[visit(v,p)[0]for v in b]
                prefix=[];currents=[];key=()
                for line in zip(*(z[:-1]for z in req),strict=True):
                    here=(*key,line)
                    if here not in cache:
                        prior=cache[key][1]if key else None
                        cache[here]=say(t,list(line),prior,axis,net,arm)
                    row,state,u=cache[here]
                    prefix.append(row)
                    currents.append(u)
                    key=here
                start=fingerprint(state)
                if ref:assert prefix==ref["prefix"]and start==ref["initial"]
                answers={}
                for label in order(FORMS,rev):
                    query=[ask(q,label)for q in b]
                    answer,next_state,z=say(t,query,state,axis,net,arm)
                    post=fingerprint(next_state)
                    later,last,v=say(t,[q[7]for q in b],next_state,axis,net,arm)
                    assert post==fingerprint(next_state)and start==fingerprint(state)
                    record=dict(output=answer,follow=later,saved=post,end=fingerprint(last))
                    if ref:assert all(ref["choices"][label][q]==a for q,a in record.items())
                    answers[label]=dict(**record,levels=observed(torch.stack((z,v),1)))
                    watch()
                block.setdefault(p,{})[arm]=dict(prefix=prefix,initial=start,
                  trace=observed(torch.stack(currents,1)),choices=answers)
            print("YARDARM",k,arm,t.clock.ticks,flush=True)
        results[str(k)]=block
    assert fingerprint(axis)==axis_hash
    return results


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
    x=source(h,i)
    old=reference(h,i)
    parent,_=base.approved(h,i)
    assert x["cfg"]["parent"]==pin(parent)
    assert old["cfg"]["parent"]==pin(x)
    fitted={a:train.load(h,i,a)for a in train.ARMS}
    info={a:pin(r["cfg"])for a,(_,r)in fitted.items()}
    expected={a:fingerprint(m.state_dict())for a,(m,_)in fitted.items()}
    cfg=dict(seed=i,training=info,policy=expected,parent=pin(x),model=x["cfg"]["model"],code=code(),deck=FIX,contrast=pin(old),practice=PRACTICE,engine=str(torch.__version__))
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
    assert all(seen[k]==r["cfg"][k]for _,r in fitted.values()for k in seen)
    models={a:m.cuda()for a,(m,_)in fitted.items()}
    step=t.clock.ticks
    assert t.clock.layout==LAYOUT
    axis,summary=calibrate(t,rev,watch)
    warm=t.clock.ticks-step
    assert summary==old["practice"]
    result=study(t,axis,old["data"],models,rev,watch)
    assert expected=={a:fingerprint(m.state_dict())for a,m in models.items()}
    assert fingerprint(t.net.state_dict())==cfg["model"]
    proof=dict(cfg=cfg,data=result,ticks=t.clock.ticks-step,practice=summary,warm=warm)
    if rev:assert proof==read(d/"exam.json")["proof"]
    watch()
    save(dest,dict(proof=proof,stamp=pin(proof),seconds=time.monotonic()-begin,
                  peak=torch.cuda.max_memory_allocated(),temp=max(temps)))
    print("YARDARM",i,phase,pin(proof)[:12],proof["ticks"],round(time.monotonic()-begin,1),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for i in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),sys.argv[3])
