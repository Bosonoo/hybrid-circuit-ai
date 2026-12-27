"""BOOKCLOTH. A closed-loop language test after checking the contact intervention."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bookcloth_say as voice
import bookcloth_cases as w
import bookcloth_probe as first
import bookcloth_counts as tr
import threader2_run as u
from threader2_run import torch,read,save,fit,sha,pin,rows,old

LIMIT=128


def scripts():
    return {**first.files(),**u.names(),**{n:sha(Path(__file__).with_name(n+".py"))for n in
                 ("bookcloth_read","bookcloth_say")}}


def path(home,i,arm):
    assert arm in w.ARMS
    d=first.path(home,i)/("writer_"+arm)
    assert d==d.resolve()
    d.mkdir(parents=True,exist_ok=True)
    return d


def act(home,out,i,a):
    gate,=rows("entry","bookcloth")
    assert gate["admit"]==1
    src,=[v for v in rows("runs","threader2")if v["arm"]==a and v["seed"]==i]
    previous=u.hall(home,i,a)
    assert sha(previous/"repeat.json")==src["replay"]
    t,key=u.actor(home,out,i,a)
    assert key["model"]==src["model"]and key["parameters"]==src["parameters"]
    gate,=[v for v in rows("fits","bookcloth")if v["arm"]==a and v["seed"]==i]
    assert gate["source"]==pin(first.files())and gate["replay"]==sha(first.path(home,i)/"repeat.json")
    assert gate["gate"]==fit.fingerprint(t.net.threader.state_dict())
    return t,dict(n=key["parameters"],model=key["model"],exam=src["exam"],early=gate["exam"],source=pin(key))


def exam(t,arm,reverse,watch):
    cases=w.deck()
    assert pin(cases)==tr.PIN
    w.check(cases)
    batches={}
    changes=torch.arange(12,device="cuda")^1
    def emit(messages,state,mode):
        log,nxt=voice.Talk.say(t,messages,state,limit=LIMIT,variant=mode)
        return log,nxt
    def confirm(messages,state,answer,new):
        prev=None if state is None else (state[0],state[1],state[2][:,:64].contiguous())
        result,after=t.say(messages,prev,limit=LIMIT)
        assert set(answer)-set(result)=={"trace_word","borrow"}
        assert all(answer[k]==v for k,v in result.items())
        assert all(torch.equal(q,r)for q,r in zip(after,(new[0],new[1],new[2][:,:64]),strict=True))
        return pin(result)
    for j in old.order(range(0,len(cases),12),reverse):
        block=cases[j:j+12]
        books={}
        for m in old.order(w.MODES,reverse):
            watch()
            state=None
            records=[]
            matches=[]
            for k in range(4):
                x=[v[0][k]for v in block]
                log,s=emit(x,state,m)
                if m=="base":matches.append(confirm(x,state,log,s))
                state=s
                records.append(log)
            starting=fit.fingerprint(state)
            branches={}
            for kind in old.order(w.BRANCH,reverse):
                watch()
                x=[v[1][w.BRANCH.index(kind)]for v in block]
                log,s=emit(x,state,m)
                if m=="base":matches.append(confirm(x,state,log,s))
                branch=dict(log=log,end=fit.fingerprint(s))
                if kind=="story":
                    stop=[v[1][3]for v in block]
                    refusal,end=emit(stop,s,m)
                    if m=="base":matches.append(confirm(stop,s,refusal,end))
                    branch.update(refusal=refusal,ending=fit.fingerprint(end))
                    if m=="both":
                        same=tuple(v.clone()for v in state)
                        ctrl,y=emit(x,same,m)
                        assert ctrl==log and fit.fingerprint(y)==branch["end"]
                        other=(*state[:2],state[2][changes])
                        altered,y=emit(x,other,m)
                        branch.update(sham=pin(ctrl),donor=altered,swapped=fit.fingerprint(y),
                                      transferred=[fit.fingerprint(r)for r in other[2]])
                assert fit.fingerprint(state)==starting
                branches[kind]=branch
            books[m]=dict(opening=records,subject=[fit.fingerprint(r)for r in state[2]],
                          origin=starting,branches=branches,parity=matches)
        batches[str(j)]=books
    return batches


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
        assert sum(u.stat().st_size for u in folder.iterdir()if u.is_file())<=160*2**20
    watch()
    agent,model=act(home,out,i,a)
    ticks=agent.clock.ticks
    log=exam(agent,a,back,watch)
    assert fit.fingerprint(agent.net.state_dict())==model["model"]
    v=dict(seed=i,arm=a,model=model,records=log,limit=LIMIT,deck=tr.PIN,scripts=scripts(),
           start=ticks,steps=agent.clock.ticks-ticks,engine=str(torch.__version__))
    if back:assert v==read(folder/"exam.json")["proof"]
    watch()
    save(f,dict(proof=v,stamp=pin(v),seconds=time.monotonic()-start,
                peak=torch.cuda.max_memory_allocated(),temp=max(temps)))
    print("BOOKCLOTH",i,a,phase,v["steps"],pin(v)[:12],round(time.monotonic()-start,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for bit in sys.argv[4:]:
        i,m=bit.split("/")
        run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),m,sys.argv[3])
