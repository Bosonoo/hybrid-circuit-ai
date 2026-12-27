"""USHER. Measurement on the paired GUESTBOOK conversations. No examiner inputs."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import guestbook_run as base
import guestpass_fit as fit
import usher_say as voice
from guestbook_run import torch,rows,read,sha,pin,revise,fingerprint,LIMIT,tr,goal,c,save
from keystone_read import old,w,PURPOSE
from guestpass_cell import SIZE
from nameplate_cases import SETS,PANELS


def scripts():
    return {**base.scripts(),**fit.scripts(),**{k:sha(Path(__file__).with_name(k+".py"))for k in
             ("usher_run","usher_say","guestpass_audit")}}


def folder(home,i):
    d=home/"v2usher28"/str(i)
    assert i in (1,2,3)and d==d.resolve()and not any((w/".git").exists()for w in (d,*d.parents))
    return d


def approve():
    candidates=[v for v in rows("gates","guestpass")if v["entry"]]
    adequate={a for a in fit.c.PROBES if sorted(v["seed"]for v in candidates if v["arm"]==a)==[1,2,3]}
    assert adequate=={"carry"}and base.approve()=="invite"


def act(home,out,i):
    current,meta=base.act(home,out,i,"settle","invite")
    earlier,=[v for v in rows("writers","guestbook")if v["seed"]==i and v["arm"]=="settle"]
    prior=base.folder(home,i,"settle")
    assert sha(prior/"repeat.json")==earlier["repeat"]and all(earlier[k]==v for k,v in meta.items())
    header,=[v for v in rows("runs","guestpass")if v["seed"]==i]
    stamp={k:header[k]for k in ("floor","gate","exam","replay")}
    assert pin(stamp)==header["source"]and stamp["exam"]==meta["course"]
    assert sha(fit.dest(home,i)/"repeat.json")==header["second"]
    assert fingerprint(current.net.floor.state_dict())==stamp["floor"]
    assert fingerprint(current.net.threader.state_dict())==stamp["gate"]
    model,entry=fit.load(home,i,"carry",stamp)
    assert header["carry"]==fingerprint(model.state_dict())
    current.net["inhibition"]=model.to("cuda")
    assert not any(p.requires_grad for p in current.net.parameters())
    t=object.__new__(voice.Talk)
    t.__dict__.update(vars(current))
    n=sum(p.numel()for p in t.net.parameters())
    assert n==52631190+SIZE
    meta.update(n=n,extra=SIZE,weights=fingerprint(t.net.state_dict()),stop=header["carry"],
          parent_exam=earlier["exam"],gate_exam=header["test"],learned_end=entry["mark"]["file"])
    return t,meta


@torch.no_grad()
def parity(t,ref):
    # The returned state includes one new part, but the other parts and all earlier
    # recorded outputs must equal the archived author with no outgoing connection.
    t.pathway="off"
    d="first"
    count=0
    for p in ("meaning","unknown","wording","ordinary","distance"):
        before=ref["episodes"][d+"_"+p+"_0"]
        cases=[c.setup(d,p,j)for j in range(12)]
        state=None
        for lines,expected in zip(zip(*(x["lines"]for x in cases),strict=True),before["calls"],strict=True):
            log,state=t.say(list(lines),state,LIMIT,"both")
            assert not any(log.pop("wait")["level"])
            assert log==expected
            count+=12
        assert fingerprint(state[:3])==before["final"]
    return count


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
                other=(*state[:2],state[2][swap],state[3])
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
def run(home,out,i,phase):
    root=folder(home,i)
    root.mkdir(parents=True,exist_ok=True)
    f=root/(phase+".json")
    prior=lambda:read(root/"exam.json")["proof"]
    if f.exists():
        saved=read(f)
        assert saved["stamp"]==pin(saved["proof"])and saved["proof"]["scripts"]==scripts()and prior()==saved["proof"]
        return
    start=time.monotonic()
    temps=[]
    def watch():
        temps.append(base.fit.guard(home,start))
        assert time.monotonic()-start<3600 and torch.cuda.max_memory_allocated()<6.5*2**30
    def space():
        assert sum(v.stat().st_size for v in root.parent.rglob("*")if v.is_file())<1536*2**20
    watch()
    space()
    t,info=act(home,out,i)
    original=read(base.folder(home,i,"settle")/"repeat.json")
    assert info["parent_exam"]==original["stamp"]==pin(original["proof"])
    compared=parity(t,original["proof"])
    del original
    watch()
    t.pathway="carry"
    ticks=t.clock.ticks
    rev=phase=="repeat"
    if rev:data=base.series(t,rev,watch)
    logs,hints=record(t,i,rev,watch)
    if not rev:data=base.series(t,rev,watch)
    assert info["weights"]==fingerprint(t.net.state_dict())
    proof=dict(seed=i,model=info,records=logs,goals=hints,limit=LIMIT,parity=compared,
               deck=tr.PIN,purpose=pin(goal(i)),scripts=scripts(),start=ticks,
               steps=t.clock.ticks-ticks,engine=str(torch.__version__),tasks=revise.DECK,episodes=data)
    if rev:assert proof==prior()
    watch()
    save(f,dict(proof=proof,stamp=pin(proof),seconds=time.monotonic()-start,
                peak=torch.cuda.max_memory_allocated(),temp=max(temps)))
    space()
    print("USHER",i,phase,compared,proof["steps"],pin(proof)[:12],round(time.monotonic()-start,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    approve()
    assert sys.argv[3]in ("exam","repeat")
    for bit in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(bit),sys.argv[3])
