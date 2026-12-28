"""SEAFARER. Two frozen authors, each with its own integrated free command and writing path."""
from pathlib import Path
import sys,time,copy,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import archway_read as previous
from archway_read import prev,torch,fit,read,save,sha,pin,old,rows,SHORTER
import archwayr_fit as course
import headland_fit as new
import seafarer_cell as voice
import seafarer_cases as cases
from seafarer_cases import ARMS,VISITS,LIMIT,seal
ROOT="v2seafarer28"
DECK="c0bba4aa44efd6cf5e7990afed13708fce196fb3f14441b68ed2d89bddcdb54f"


def scripts():
    return dict(original=pin(previous.scripts()),receiver=pin(new.code()),writer=sha(Path(voice.__file__)),
                cases=sha(Path(cases.__file__)),run=sha(Path(__file__)))


def path(h,i,a):
    d=h/ROOT/str(i)/a
    assert i in (1,2,3)and a in ARMS and d==d.resolve()and h.is_dir()
    assert not any((p/".git").exists()for p in d.parents)
    d.mkdir(parents=True,exist_ok=True)
    return d


def command(home,i,receipt):
    # CPU fits are reloaded into the GPU writer. Check the exact source and optimizer receipt.
    d=new.place(home,i,"bound")
    pre,end=[read(d/(v+".json"))for v in ("pre","fit")]
    cfg=end["cfg"]
    assert cfg==pre["cfg"]and cfg["arm"]=="bound"and cfg["seed"]==i
    assert cfg["deck"]==new.DECK and cfg["code"]==new.code()and cfg["params"]==new.PARAMS
    assert cfg["engine"].split("+")[0]==str(torch.__version__).split("+")[0]
    assert len(end["rows"])==1024 and end["rows"][:110]==pre["rows"]and end["replay"]==10
    assert cfg["course"]==new.COURSE[i-1]==receipt["course"]
    for part,k in ((pre,100),(end,1024)):
        obj=new.checkpoint(d,k,cfg,part["mark"])
        assert fit.fingerprint(obj["net"])==part["rows"][k-1]["model"] and obj["log"]==pin(part["rows"][:k])
    assert end["mark"]["file"]==receipt["end"]and receipt["model"]==fit.fingerprint(obj["net"])
    q=new.Task("bound")
    q.load_state_dict(obj["net"],strict=True)
    return q.eval().requires_grad_(False).cuda()


def author(home,out,i,a):
    take,=rows("entry","headland")
    assert take["admit"]==1 and take["seeds"]==3
    t,meta=prev.act(home,out,i,"return")
    oldref,=[r for r in rows("fits","archwayr")if r["seed"]==i and r["arm"]=="rc"]
    ref,=[r for r in rows("runs","headland")if r["seed"]==i and r["arm"]==a]
    dst=new.place(home,i)
    assert ref["repeat"]==sha(dst/"repeat.json") and ref["deck"]==new.DECK
    floor,_,src=course.base.load(home,i,"keep",copy.deepcopy(t.net.floor).cpu())
    head,fit1=course.load(home,i,"rc","cuda")
    assert src["cfg"]["floor"]==fit.fingerprint(t.net.floor.state_dict())
    assert fit.fingerprint(t.net.threader.state_dict())==oldref["encoder"]==fit1["cfg"]["encoder"]
    assert fit.fingerprint(floor.state_dict())==oldref["floor"]==fit1["cfg"]["floor"]
    assert fit.fingerprint(head.state_dict())==oldref["model"]==ref["reader"]
    assert oldref["final"]==fit1["mark"]["file"]
    assert sha(course.path(home,i,"rc")/"repeat.json")==oldref["repeat"]
    t.net["floor"]=floor.cuda()
    t.net["archway"]=head
    opening=[r[0]for r in cases.prior()[:12]]
    first,x=previous.voice.Talk.say(t,opening,limit=LIMIT,method="learn",check=True)
    second,y=voice.Talk.say(t,opening,limit=LIMIT,check=True)
    register=second.pop("register")
    assert first==second and fit.fingerprint(y[:3])==fit.fingerprint(x)
    if a=="bound":t.net["archway"]=voice.Reader(head,command(home,i,ref)).eval().requires_grad_(False)
    total=sum(p.numel()for p in t.net.parameters())
    difference=0 if a=="register"else new.PARAMS-sum(p.numel()for p in head.instruction.parameters())
    assert total==meta["n"]+oldref["added"]+difference
    return t,dict(n=total,model=fit.fingerprint(t.net.state_dict()),floor=oldref["floor"],
                  reader=ref["model"],component=ref["exam"],author=meta["model"],parity=pin(first),initial=register)


def exam(t,reverse,watch):
    def say(lines,s=None):return voice.Talk.say(t,lines,s,limit=LIMIT)
    result={}
    for n in old.order(range(len(VISITS)),reverse):
        deck=cases.cases(n)
        batches={}
        for k in old.order(range(0,len(deck),12),reverse):
            watch()
            batch=deck[k:k+12]
            opens=[]
            start=None
            for idx in range(len(batch[0][0])if n else 1):
                lines=[h[0][idx]if n else h[0]for h in batch]
                record,start=say(lines,start)
                opens.append(record)
            mark=fit.fingerprint(start)
            branches={}
            for m in old.order(range(6 if n else 1),reverse):
                if not n:questions=[s[1]for s in batch]
                elif m<4:questions=[s[1][m]for s in batch]
                else:questions=[s[m-1]for s in batch]
                reply,end=say(questions,start)
                assert fit.fingerprint(start)==mark
                branches[str(m)]=dict(record=reply,end=fit.fingerprint(end))
            batches[str(k)]=dict(opens=opens,mark=mark,branches=branches)
        result[str(n)]=batches
    return result


@torch.no_grad()
def run(home,out,i,a,phase,started):
    assert phase in ("exam","repeat")and seal()==DECK and LIMIT==SHORTER
    back=phase=="repeat"
    folder=path(home,i,a)
    dst=folder/(phase+".json")
    if dst.exists():
        r=read(dst)
        assert pin(r["proof"])==r["stamp"]and r["proof"]["scripts"]==scripts()
        if back:assert r["proof"]==read(folder/"exam.json")["proof"]
        return
    start=time.monotonic()
    temps=[]
    def watch():
        temps.append(fit.old.status(home,start))
        assert torch.cuda.max_memory_allocated()<6.5*2**30
        assert sum(p.stat().st_size for p in folder.parent.rglob("*")if p.is_file())<=320*2**20
        assert time.monotonic()-started<5400 and shutil.disk_usage(home).free>17*2**30
    watch()
    agent,model=author(home,out,i,a)
    initial=agent.clock.ticks
    log=exam(agent,back,watch)
    assert fit.fingerprint(agent.net.state_dict())==model["model"]
    proof=dict(seed=i,arm=a,model=model,records=log,limit=LIMIT,deck=DECK,scripts=scripts(),
           start=initial,steps=agent.clock.ticks-initial,engine=str(torch.__version__))
    if back:assert proof==read(folder/"exam.json")["proof"]
    watch()
    save(dst,dict(proof=proof,stamp=pin(proof),seconds=time.monotonic()-start,
                  peak=torch.cuda.max_memory_allocated(),temp=max(temps)))
    print("SEAFARER",i,a,phase,proof["steps"],pin(proof)[:12],round(time.monotonic()-start,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for idx in sys.argv[4:]:
        t0=time.monotonic()
        for arm in old.order(ARMS,sys.argv[3]=="repeat"):
            run(Path(sys.argv[1]),Path(sys.argv[2]),int(idx),arm,sys.argv[3],t0)
