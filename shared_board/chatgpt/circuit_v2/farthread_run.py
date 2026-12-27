"""FARTHREAD. Independent fresh-process examination inside the running 52M circuit."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from patchwork_read import (fit,old,torch,sha,save,read,c,ctl,wire,p,SHORTER,Talk,freeze,
                            legacy,restore_or_record,LIMIT,evidence,dialogue)
from farthread_fit import Insert,load,path,ref,cases,pin as stamp
from farthread_counts import PORTS
from storyfork_run import source


def scripts():
    return {**evidence(),**{k:sha(Path(__file__).with_name(k+".py"))for k in
            ("farthread_run","farthread_cell","farthread_cases","farthread_fit","farthread_counts")}}


def bridged(talker,i,back,watch):
    entries=cases.controls(i)
    table={}
    module=talker.net.floor
    contact=module.base if isinstance(module,Insert)else module
    for b in old.order(range(0,48,12),back):
        group=entries[b:b+12]
        lines=[x[1]for x in group]
        before=fit.fingerprint(talker.net.state_dict())
        # Unrestricted replies are completed before the examiner has access to
        # an option index. Each diagnostic reads the same inputs from reset.
        table[str(b)]={"normal":talker.say(lines,limit=SHORTER)[0]}
        templates=[]
        for n in range(12):
            mask=[False]*max(len(cases.parts(x))for x in lines)
            allowed=[]
            for r in (n,n^1):
                mask[cases.offset(lines[n],group[r][2])]=True
                allowed.append(list(mask))
            templates.append(allowed)
        assert all(sum(t[0])==1 and sum(t[1])==2 for t in templates)
        for key,k in (("pair",1),("target",0)):
            allowed=torch.tensor([t[k]for t in templates],device=talker.allowed.device)
            def choose(module,args,out):
                # Masking before the bounded residual keeps the original
                # ordering on the permitted sites. The other weights vanish.
                return torch.stack((out[:,:,0].masked_fill(~allowed,-1.e4),out[:,:,1]),-1)
            hook=contact.saline.register_forward_hook(choose)
            try:table[str(b)][key]=talker.say(lines,limit=SHORTER)[0]
            finally:hook.remove()
        assert not contact.saline._forward_hooks
        assert fit.fingerprint(talker.net.state_dict())==before
        watch()
    return table


@torch.no_grad()
def run(home,out,i,arm,phase):
    assert phase in ("exam","repeat")and arm in PORTS
    back=phase=="repeat"
    t=time.monotonic()
    d=path(home,i,arm)
    d.mkdir(exist_ok=True,parents=True)
    baseline=ref(i)
    lab,identity,old_data=source(home,i,"mixed")
    assert baseline["writer"]==identity["weights"]
    active=arm!="parent"
    temps=[]
    def watch():
        assert sum(q.stat().st_size for q in d.iterdir()if q.is_file())<128*2**20
        temps.append(fit.old.status(home,t))
    watch()
    target=d/(phase+".json")
    if target.exists():
        receipt=read(target)["proof"]
        assert receipt["pin"]["code"]==scripts()and receipt["pin"]["base"]==baseline
        if back:assert receipt==read(d/"exam.json")["proof"]
        return
    net,lex,s,receipt=lab.ready(home,out,i,"mixed")
    assert fit.fingerprint(net.state_dict())==identity["weights"]
    if active:
        extra,trained=load(home,i,arm,"cuda")
        net["floor"]=Insert(net.floor,extra)
    part=net.floor.base if active else net.floor
    talker=Talk(net,lex,s,fit.PORT)
    # Test an explicitly neutral correction on a real branch in deployment.
    if active:
        weight=extra.wire.weight.clone()
        extra.wire.weight.zero_()
    unit=[q[0][0]for q in c.exam(i,"familiar")[:12]]
    z,hold=talker.say(unit)
    assert [z]==old_data["0"]["before"]and fit.fingerprint(hold)==old_data["0"]["state"]
    if active:extra.wire.weight.copy_(weight)
    before=fit.fingerprint(net.state_dict())
    pin=dict(arm=arm,seed=i,engine=str(torch.__version__),base=baseline,code=scripts(),
            correction=sha(d/"fit.json")if active else "none",mask=freeze(talker.allowed),
            neutral=stamp(z),count=sum(v.numel()for v in net.parameters()),limit=LIMIT,short=SHORTER)
    bridge=bridged(talker,i,back,watch)
    panels={}
    previous=prompts=resume=None
    if active:
        previous=legacy(talker,home,i,back,watch)
        prompts=dialogue(talker,i,watch,back)
        print("FARTHREAD",i,arm,phase,"dialogue",talker.clock.ticks,flush=True)
        for name in old.order(c.PANELS,back):
            deck=c.exam(i,name)
            logs={}
            for b in old.order(range(0,len(deck),12),back):
                if b%24==0:watch()
                section=deck[b:b+12]
                intro=[]
                history=None
                for lines in zip(*(z[0]for z in section),strict=True):
                    trace,history=talker.say(list(lines),history)
                    intro.append(trace)
                state=fit.fingerprint(history)
                if name=="updates"and b==0:
                    history,resume=restore_or_record(d,history,back)
                turns={}
                for what in old.order(("holder","place",c.NEWS,c.TALE,c.CANCEL),back):
                    record,next_state=talker.say([z[1][what]for z in section],history)
                    turns[what]=record
                    if what==c.TALE:
                        turns["follow"]=talker.say([z[3]for z in section],next_state)[0]
                assert fit.fingerprint(history)==state
                logs[str(b)]=dict(before=intro,state=state,arms=dict(normal=turns))
            panels[name]=logs
            print("FARTHREAD",i,arm,phase,name,talker.clock.ticks,round(time.monotonic()-t,2),flush=True)
        for key,batch in panels["goal"].items():
            matched=panels["familiar"][key]
            assert matched["before"]==batch["before"]and matched["state"]==batch["state"]
            for mode in ("holder","place",c.NEWS,c.CANCEL):
                assert batch["arms"]["normal"][mode]==matched["arms"]["normal"][mode]
    assert before==fit.fingerprint(net.state_dict())
    proof=dict(pin=pin,bridge=bridge,panels=panels,legacy=previous,saved=resume,weights=before,
               prompts=prompts,ticks=talker.clock.ticks)
    if back:assert read(d/"exam.json")["proof"]==proof
    watch()
    save(target,dict(proof=proof,stamp=wire.stamp(proof),seconds=time.monotonic()-t,
                     peak=torch.cuda.max_memory_allocated(),max_temp=max(temps)))
    print("FARTHREAD",i,arm,phase,wire.stamp(proof)[:16],flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    home,out=map(Path,sys.argv[1:3])
    for tag in sys.argv[4:]:
        i,a=tag.split("/")
        run(home,out,int(i),a,sys.argv[3])
