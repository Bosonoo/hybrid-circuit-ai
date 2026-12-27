"""GUESTBOOK. Give each held-out history to one author, with no assessment signal."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import guestword_run as trial
import nameplate_cases as c
import nameplate_counts as entry
import nameplate_fit as revise
import guestbook_say as talk
import playhouse_read as original
from playhouse_read import torch,sha,fingerprint,fit,rows,pin,read,save,LIMIT,tr,goal,record
from nameplate_cases import SETS,PANELS
ARMS=("parent","cut","settle")


def scripts():
    return {**original.scripts(),**revise.scripts(),**{k:sha(Path(__file__).with_name(k+".py"))for k in
                         ("nameplate_counts","guestbook_say","guestbook_run","bookcloth_say","quarry_say")}}


def folder(home,i,a):
    assert i in (1,2,3) and a in ARMS
    p=home/"v2guestbook28"/(a+str(i))
    assert p==p.resolve()and all(not (f/".git").exists()for f in (p,*p.parents))
    return p


def approve():
    r=entry.verify()
    assert len(r["gates"])==3 and all(v["author"]for v in r["gates"])
    assert c.digest()==revise.DECK and len(r["decision"])==12 and all(v["entry"]for v in r["decision"])
    return "invite"


def act(home,out,i,a,method):
    replay,=[v for v in rows("runs","guestword")if v["seed"]==i]
    assert replay["replay"]==sha(trial.path(home,i)/"repeat.json")
    layer,_,s,stamp,_=trial.parent(home,i)
    assert all(replay[k]==v for k,v in stamp.items())
    entry_row,=[q for q in rows("runs","nameplate")if q["seed"]==i and q["arm"]=="vary"]
    assert entry_row["replay"]==sha(revise.path(home,i,"vary")/"repeat.json")
    assert entry_row["guest"]==replay["exam"]and entry_row["latest"]==revise.DECK
    assert all(entry_row[k]==v for k,v in stamp.items())
    gate,course=revise.load(home,i,"vary","cuda")
    assert course["mark"]["file"]==entry_row["final"]and entry_row["controller"]==fingerprint(gate.state_dict())
    assert entry_row["fit"]==sha(revise.path(home,i,"vary")/"fit.json")
    initial=original.path(home,i,"linked")
    parent,=[v for v in rows("writers","playhouse")if v["seed"]==i and v["arm"]=="linked"]
    assert parent["repeat"]==sha(initial/"repeat.json")and parent["model"]==replay["net"]
    t,info=original.act(home,out,i,"linked")
    assert info["model"]==parent["model"]==fingerprint(t.net.state_dict())
    assert fingerprint(t.net.floor.state_dict())==stamp["base"]
    assert fingerprint(t.net.threader.state_dict())==stamp["topic"]
    assert torch.equal(t.surface.body.cpu(),s.body.cpu())
    actor=object.__new__(talk.Talk)
    actor.__dict__.update(vars(t))
    actor.view="old"if a=="parent"else method
    actor.way="settle"if a=="settle"else"base"
    if a!="parent":
        actor.net.floor.load_state_dict(layer.state_dict(),strict=True)
        actor.net.threader.load_state_dict(gate.state_dict(),strict=True)
        assert fingerprint(actor.net.floor.state_dict())==stamp["model"]
        assert fingerprint(actor.net.threader.state_dict())==entry_row["controller"]
    assert not any(p.requires_grad for p in actor.net.parameters())
    assert sum(p.numel()for p in actor.net.parameters())==52631190
    info.update(active=fingerprint(actor.net.state_dict()),view=actor.view,way=actor.way,
                course=entry_row["exam"],guest=replay["exam"],replay=parent["exam"])
    assert (info["active"]==info["model"])==(a=="parent")
    return actor,info


def series(t,rev,watch):
    data={}
    keys=[(d,p,k)for d in SETS for p in PANELS for k in range(0,48,12)]
    for d,p,k in (keys[::-1]if rev else keys):
        watch()
        batch=[c.setup(d,p,j)for j in range(k,k+12)]
        n,={len(x["lines"])for x in batch}
        calls=[]
        state=None
        for slot in range(n):
            log,state=t.say([v["lines"][slot]for v in batch],state,LIMIT,"both")
            calls.append(log)
        data[d+"_"+p+"_"+str(k)]=dict(calls=calls,final=fingerprint(state))
    return data


@torch.no_grad()
def run(home,out,i,a,phase,method):
    assert phase in ("exam","repeat")
    root=folder(home,i,a)
    root.mkdir(parents=True,exist_ok=True)
    f=root/(phase+".json")
    prior=lambda:read(root/"exam.json")["proof"]
    if f.exists():
        r=read(f)
        assert r["stamp"]==pin(r["proof"]) and r["proof"]["scripts"]==scripts()
        assert r["proof"]["method"]==method and r["proof"]==prior()
        return
    start=time.monotonic()
    temps=[]
    def watch():
        temps.append(fit.guard(home,start))
        assert time.monotonic()-start<3600
        assert torch.cuda.max_memory_allocated()<6.5*2**30
    def space():
        assert sum(v.stat().st_size for v in root.parent.rglob("*")if v.is_file())<1536*2**20
    space()
    watch()
    t,info=act(home,out,i,a,method)
    ticks=t.clock.ticks
    rev=phase=="repeat"
    if rev:data=series(t,rev,watch)
    logs,hints=record(t,i,rev,watch)
    if a=="parent":
        ref=read(original.path(home,i,"linked")/"repeat.json")["proof"]
        assert logs==ref["records"]and hints==ref["goals"]
    if not rev:data=series(t,rev,watch)
    assert info["active"]==fingerprint(t.net.state_dict())
    proof=dict(seed=i,arm=a,method=method,model=info,records=logs,goals=hints,limit=LIMIT,
               deck=tr.PIN,purpose=pin(goal(i)),scripts=scripts(),start=ticks,
               steps=t.clock.ticks-ticks,engine=str(torch.__version__),tasks=revise.DECK,episodes=data)
    if rev:assert proof==prior()
    watch()
    save(f,dict(proof=proof,stamp=pin(proof),seconds=time.monotonic()-start,
                peak=torch.cuda.max_memory_allocated(),temp=max(temps)))
    space()
    print("GUESTBOOK",i,a,phase,proof["steps"],pin(proof)[:12],round(time.monotonic()-start,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    method=approve()
    for bit in sys.argv[4:]:
        for a in ARMS:run(Path(sys.argv[1]),Path(sys.argv[2]),int(bit),a,sys.argv[3],method)
