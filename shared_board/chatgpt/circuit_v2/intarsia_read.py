"""INTARSIA. Direct autonomous author from one persistent numerical state."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import followspotlive_read as proof
import intarsia_train as fit
DEPTH=fit.DEPTH
import followspotlive_cell as voice
from followspotlive_cell import ARMS
from overture_read import (lab,pin,LIMIT,torch,w,tr,read,sha,save,rows,
    record,PURPOSE,goal,fingerprint,prompts)


def scripts():
    return {**fit.code(),"intarsia_read":sha(Path(__file__))}


def path(home,i,a):
    assert i in (1,2,3)and a in ARMS
    p=fit.place(home,i,"select")/a
    assert p==p.resolve()
    return p


def act(home,out,i,a):
    arm="select"
    net,lex,s,base=fit.ready(home,out,i,arm)
    net.writer.goal.method="both"if a=="select"else"uniform"
    supply=base["cfg"]["selector"]
    n=sum(p.numel()for p in net.parameters())
    state=fingerprint(net.state_dict())
    assert n==52721688 and not any(p.requires_grad for p in net.parameters())
    assert net.returning.weight.abs().max()>0.
    # The graph plays the captured connections on every subsequent tick.
    with lab.routed(net,"slow",cut=False):
        t=voice.Talk(net,lex,s,fit.PORT,DEPTH[arm])
        # Exercise the capture using a non-silent native request state.
        value=t.clock
        test=[tuple(x.clone() for x in g)for g in value.init]
        test[-2][0].fill_(.5)
        test[-2][3].fill_(1.)
        test[-2][4].fill_(.5)
        test=tuple(test)
        value.buf.copy_(voice.pack(test))
        value.x.fill_(2)
        expected=voice.voltage(net.writer,value.x,value.current,DEPTH[arm],test)
        actual=value.one()
        assert torch.equal(actual,torch.cat((expected[0][:,0],voice.pack(expected[1])),1))
        assert torch.equal(value.v,expected[2][:,0])
    absent=voice.voltage(net.writer,value.x,value.current,DEPTH[arm],test)
    assert not torch.equal(absent[2],expected[2])
    value.buf.copy_(voice.pack(value.init))
    value.x.fill_(1)
    return t,dict(n=n,model=state,arm_code=ARMS.index(a),trained=base["model"],single=base["last"],**supply)


@torch.no_grad()
def run(home,out,i,a,phase):
    assert phase in ("exam","repeat")
    folder=path(home,i,a)
    folder.mkdir(parents=True,exist_ok=True)
    f=folder/(phase+".json")
    if f.is_file():
        r=read(f)
        assert pin(r["proof"])==r["stamp"]and r["proof"]["scripts"]==scripts()
        if phase=="repeat":assert r["proof"]==read(folder/"exam.json")["proof"]
        return
    start=time.monotonic()
    temps=[]
    def watch():
        assert sum(p.stat().st_size for p in folder.parent.rglob("*")if p.is_file())<2**30
        assert time.monotonic()-start<3600
        temps.append(fit.guard(home,start))
        assert torch.cuda.max_memory_allocated()<6.5*2**30
    watch()
    t,model=act(home,out,i,a)
    ticks=t.clock.ticks
    logs,hints=record(t,i,phase=="repeat",watch)
    extra=prompts.record(t,phase=="repeat",watch)
    assert fingerprint(t.net.state_dict())==model["model"]
    proof=dict(seed=i,arm=a,model=model,records=logs,goals=hints,limit=LIMIT,deck=tr.PIN,
               events=extra,prompts=prompts.PIN,purpose=pin(goal(i)),scripts=scripts(),start=ticks,steps=t.clock.ticks-ticks,
               engine=str(torch.__version__))
    if phase=="repeat":assert proof==read(folder/"exam.json")["proof"]
    watch()
    save(f,dict(proof=proof,stamp=pin(proof),seconds=time.monotonic()-start,
                peak=torch.cuda.max_memory_allocated(),temp=max(temps)))
    print("INTARSIA",i,a,phase,proof["steps"],pin(proof)[:12],round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for arg in sys.argv[4:]:
        for a in (ARMS[::-1]if sys.argv[3]=="repeat"else ARMS):
            run(Path(sys.argv[1]),Path(sys.argv[2]),int(arg),a,sys.argv[3])
