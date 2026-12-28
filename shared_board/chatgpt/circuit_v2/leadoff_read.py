"""LEADOFF. Reuse the exact KEYSTONE free author exam. All 52M states continuous."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import keystone_read as older
import leadoff_train as fit
import foyer_say as voice
from leadoff_cases import ARMS,DEPTH
from stagecall_cases import pin
from keystone_read import LIMIT,torch,w,tr,read,sha,save,rows,record,PURPOSE,goal
from leadoff_train import fingerprint,lab
import promptbook_run as prompts
ROUTES=(*ARMS,*(a+'_cut'for a in ARMS))


def scripts():
    return {**prompts.files(),**fit.code(),"leadoff_read":sha(Path(__file__)),"foyer_say":sha(Path(__file__).with_name("foyer_say.py")),"quarry_teach":sha(Path(__file__).with_name("quarry_teach.py"))}


def path(home,i,a):
    assert a in ROUTES
    return fit.place(home,i,a.removesuffix('_cut'))/('disconnected'if a.endswith('_cut')else 'writer')


def act(home,out,i,a):
    arm=a.removesuffix('_cut')
    net,lex,s,base=fit.ready(home,out,i,arm)
    n=sum(p.numel()for p in net.parameters())
    assert n==52713110 and not any(p.requires_grad for p in net.parameters())
    state=fingerprint(net.state_dict())
    cfg=base["cfg"]
    assert state!=cfg["original"]
    assert net.returning.weight.abs().max()>0.
    # The graph plays the captured connections on every subsequent tick.
    with lab.routed(net,"slow",cut=a.endswith('_cut')):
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
    assert torch.equal(absent[2],expected[2])==a.endswith("_cut")
    value.buf.copy_(voice.pack(value.init))
    value.x.fill_(1)
    return t,dict(n=n,model=state,base=cfg["original"],read=cfg["read"],carry=cfg["carry"],
                  config=pin(cfg),learned=base["model"],last=base["last"],fit=base["fit"])


@torch.no_grad()
def run(home,out,i,a,phase):
    assert phase in ("exam","repeat")
    folder=path(home,i,a)
    folder.mkdir(exist_ok=True)
    f=folder/(phase+".json")
    if f.is_file():
        r=read(f)
        assert pin(r["proof"])==r["stamp"]and r["proof"]["scripts"]==scripts()
        if phase=="repeat":assert r["proof"]==read(folder/"exam.json")["proof"]
        return
    start=time.monotonic()
    temps=[]
    def watch():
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
    print("LEADOFF",i,a,phase,proof["steps"],pin(proof)[:12],round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for bit in sys.argv[4:]:
        i,a=bit.split("/")
        for route in ((a+"_cut",a)if sys.argv[3]=="repeat"else(a,a+"_cut")):run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),route,sys.argv[3])
