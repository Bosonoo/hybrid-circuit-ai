"""KEYSTONE autonomous outputs. Unchanged condition order or exact reverse."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bookcloth_read as prev
import threader2_fit as sel
import treadle_fit as carry
import keystone_train as fit
import quarry_say as voice
from keystone_cases import ARMS,DEPTH,pin
from brocade_cases import exam as items
from bookcloth_read import LIMIT,torch,w,tr,read,sha,save,rows,old
from keystone_train import fingerprint


PURPOSE=("15e4ae30c2079a9fcce7c5e3aad649a84c8eeaf0b5d153ee2ee3e2fd779f9756",
         "1eb3eaa8ebc4676f1ae62a9adb8fd6adb8ff026da4174e5ec54904ed63c8a581",
         "e9f64eab875798aa39ef7ed03a133aad829faa36260f03742a4b4b7376dd91f3")


def scripts():
    return {**prev.scripts(),**fit.code(),**{n:sha(Path(__file__).with_name(n+".py"))
             for n in ("keystone_read","quarry_say")}}


def goal(i):
    return [(opening,ask["story"],roles)for opening,ask,roles,_,_ in items(i,"goal")]


def path(home,i,a):
    return fit.place(home,i,a)/"writer"


def act(home,out,i,a):
    net,lex,s,base=fit.ready(home,out,i,a)
    trained=fingerprint(net.state_dict())
    gate,teacher=sel.load(home,i,"rc","cuda")
    assert fingerprint(s.body.cpu())==teacher["cfg"]["view"]
    earlier,= [v for v in rows("fits","threader2")if v["arm"]=="rc"and v["seed"]==i]
    assert fingerprint(gate.state_dict())==earlier["model"]and teacher["mark"]["file"]==earlier["final"]
    step,history=carry.load(home,i,"carry","cuda")
    c,= [v for v in rows("runs","treadle")if v["arm"]=="carry"and v["seed"]==i]
    assert fingerprint(step.state_dict())==history["rows"][-1]["net"]
    assert history["mark"]["file"]==c["final"]
    assert step.arm=="carry"
    net["treadle"]=step
    net["threader"]=gate
    n=sum(p.numel()for p in net.parameters())
    assert n==52631190 and not any(p.requires_grad for p in net.parameters())
    fingerprint0=fingerprint(net.state_dict())
    actor=voice.Talk(net,lex,s,fit.PORT,DEPTH[a])
    return actor,dict(n=n,base=trained,model=fingerprint0,read=earlier["final"],carry=c["final"],
                      config=pin(base["cfg"]),learned=base["model"],last=base["last"],fit=base["fit"])


def record(t,i,reverse,watch):
    # Only the owner line is passed to say(). The examiner has the outcomes.
    visits=w.deck()
    assert pin(visits)==tr.PIN and len(visits)==48
    targets=goal(i)
    assert len(targets)==48 and pin(targets)==PURPOSE[i-1]
    log={}
    goals={}
    swap=torch.arange(12,device="cuda")^1
    def emit(x,s=None):return t.say(x,s,limit=LIMIT,variant="both")
    for j in old.order(range(0,48,12),reverse):
        watch()
        view=visits[j:j+12]
        state=None
        opening=[]
        for k in range(4):
            msg,state=emit([v[0][k]for v in view],state)
            opening.append(msg)
        prior=fingerprint(state)
        branches={}
        for kind in old.order(w.BRANCH,reverse):
            watch()
            messages=[v[1][w.BRANCH.index(kind)]for v in view]
            trial,end=emit(messages,state)
            part=dict(log=trial,end=fingerprint(end))
            if kind=="story":
                retry,new=emit([v[1][3]for v in view],end)
                part.update(refusal=retry,ending=fingerprint(new))
                # Donor changes just the subject, preserving the ordinary
                # lexical and floor banks. Sham is a real clone and rerun.
                same,repeat=emit(messages,tuple(v.clone()for v in state))
                assert same==trial and fingerprint(repeat)==part["end"]
                other=(*state[:2],state[2][swap])
                altered,exchange=emit(messages,other)
                part.update(sham=pin(same),donor=altered,swapped=fingerprint(exchange),
                    transferred=[fingerprint(r)for r in other[2]])
            assert fingerprint(state)==prior
            branches[kind]=part
        log[str(j)]={"both":dict(opening=opening,subject=[fingerprint(r)for r in state[2]],
                                    origin=prior,branches=branches,parity=[prior])}
        other=targets[j:j+12]
        initial=[]
        s=None
        for requests in zip(*(v[0]for v in other),strict=True):
            x,s=emit(requests,s)
            initial.append(x)
        a,s=emit([v[1]for v in other],s)
        goals[str(j)]=dict(opening=initial,goal=a,end=fingerprint(s))
    return log,goals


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
    assert fingerprint(t.net.state_dict())==model["model"]
    proof=dict(seed=i,arm=a,model=model,records=logs,goals=hints,limit=LIMIT,deck=tr.PIN,
               purpose=pin(goal(i)),scripts=scripts(),start=ticks,steps=t.clock.ticks-ticks,
               engine=str(torch.__version__))
    if phase=="repeat":assert proof==read(folder/"exam.json")["proof"]
    watch()
    save(f,dict(proof=proof,stamp=pin(proof),seconds=time.monotonic()-start,
                peak=torch.cuda.max_memory_allocated(),temp=max(temps)))
    print("KEYSTONE",i,a,phase,proof["steps"],pin(proof)[:12],round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for bit in sys.argv[4:]:
        i,a=bit.split("/")
        run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),a,sys.argv[3])
