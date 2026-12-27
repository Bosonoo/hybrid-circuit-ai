"""ARCHWAY. One unassisted writer, with independent reverse-order repeat."""
from pathlib import Path
import sys,time,copy
sys.path.insert(0,str(Path(__file__).resolve().parent))
import marquetry_read as prev
import archway_say as voice
import archway_measure as trial
from archway_measure import f,w
import archway_language as challenge
from threader2_run import torch,read,save,fit,sha,SHORTER,pin,rows,old


def scripts():
    return {**prev.scripts(),**trial.version(),**{n:sha(Path(__file__).with_name(n+".py"))
             for n in ("archway_read","archway_say","archway_language")}}


def path(home,i,method):
    assert i in (1,2,3)and method in w.FAMILIES
    d=f.path(home,i)/("writer_"+method)
    assert d==d.resolve()
    d.mkdir(parents=True,exist_ok=True)
    return d


def act(home,out,i,a):
    assert list(rows("entry","archway"))[0]["admit"]==1
    t,first=prev.act(home,out,i,f.cell.PRE[a])
    rec,=[r for r in rows("fits","archway")if r["seed"]==i and r["arm"]==a]
    # Verify all parameters, not just the parent checkpoint's filename.
    original=t.net.floor
    floor,_,src=f.base.load(home,i,"keep",copy.deepcopy(original).cpu())
    head,fit1=f.load(home,i,a,"cuda")
    assert src["cfg"]["floor"]==fit.fingerprint(original.state_dict())
    assert fit.fingerprint(t.net.threader.state_dict())==rec["encoder"]==fit1["cfg"]["encoder"]
    assert fit.fingerprint(floor.state_dict())==rec["floor"]==fit1["cfg"]["floor"]
    assert fit.fingerprint(head.state_dict())==rec["model"]and fit1["mark"]["file"]==rec["final"]
    assert sha(f.path(home,i,a)/"repeat.json")==rec["repeat"]
    intro=[y[0]for y in challenge.prior()[:12]]
    v,s=prev.voice.Talk.say(t,intro,limit=SHORTER)
    t.net["archway"]=head
    u,r=voice.Talk.say(t,intro,limit=SHORTER,method="base")
    assert u==v and fit.fingerprint(s)==fit.fingerprint(r)
    n=sum(p.numel()for p in t.net.parameters())
    assert n==first["n"]+rec["added"]
    t.net["floor"]=floor.cuda()
    language=fit.fingerprint(t.net.state_dict())
    # One parity check on pre-committed examples. No optimization or selection.
    voice.Talk.say(t,intro,limit=SHORTER,method="learn",check=True)
    return t,original,dict(n=n,model=language,author=first["model"],component=rec["result"],
                previous=rec["encoder"],head=rec["model"],parity=pin(v))


def exam(t,original,reverse,watch):
    active=t.net.floor
    def say(lines,s=None):
        return voice.Talk.say(t,lines,s,limit=SHORTER,method=mode)
    results={}
    for mode in old.order(challenge.CHOICES,reverse):
        t.net["floor"]=original if mode=="base"else active
        panels={}
        for d in old.order((0,*challenge.DEPTHS),reverse):
            deck=challenge.cases(d)if d else challenge.prior()
            batches={}
            for k in old.order(range(0,len(deck),12),reverse):
                watch()
                batch=deck[k:k+12]
                opens=[]
                start=None
                for idx in range(len(batch[0][0])if d else 1):
                    lines=[h[0][idx]if d else h[0]for h in batch]
                    record,start=say(lines,start)
                    opens.append(record)
                mark=fit.fingerprint(start)
                branches={}
                for m in old.order(range(6 if d else 1),reverse):
                    if not d:questions=[s[1]for s in batch]
                    elif m<4:questions=[s[1][m]for s in batch]
                    else:questions=[s[m-1]for s in batch]
                    reply,end=say(questions,start)
                    assert fit.fingerprint(start)==mark
                    branches[str(m)]=dict(record=reply,end=fit.fingerprint(end))
                batches[str(k)]=dict(opens=opens,mark=mark,branches=branches)
            panels[str(d)]=batches
        results[mode]=panels
    t.net["floor"]=active
    return results


@torch.no_grad()
def run(home,out,i,a,phase):
    assert phase in ("exam","repeat")
    back=phase=="repeat"
    folder=path(home,i,a)
    f=folder/(phase+".json")
    if f.exists():
        r=read(f)
        assert pin(r["proof"])==r["stamp"]and r["proof"]["scripts"]==scripts()
        if back:assert r["proof"]==read(folder/"exam.json")["proof"]
        return
    start=time.monotonic()
    temps=[]
    def watch():
        temps.append(fit.old.status(home,start))
        assert torch.cuda.max_memory_allocated()<6.5*2**30
        assert sum(u.stat().st_size for u in folder.iterdir()if u.is_file())<=250*2**20
    watch()
    agent,original,model=act(home,out,i,a)
    ticks=agent.clock.ticks
    log=exam(agent,original,back,watch)
    assert fit.fingerprint(agent.net.state_dict())==model["model"]
    v=dict(seed=i,arm=a,model=model,records=log,limit=SHORTER,deck=challenge.signature(),scripts=scripts(),
           start=ticks,steps=agent.clock.ticks-ticks,engine=str(torch.__version__))
    if back:assert v==read(folder/"exam.json")["proof"]
    watch()
    save(f,dict(proof=v,stamp=pin(v),seconds=time.monotonic()-start,
                peak=torch.cuda.max_memory_allocated(),temp=max(temps)))
    print("ARCHWAY",i,a,phase,v["steps"],pin(v)[:12],round(time.monotonic()-start,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for bit in sys.argv[4:]:
        i,m=bit.split("/")
        run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),m,sys.argv[3])
