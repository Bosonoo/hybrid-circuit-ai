"""MARQUETRY. Compare direct free language after the independent question screen."""
from pathlib import Path
import time,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import marquetry_say as voice
import latchkey_say as prior
import marquetry_cases as w
import marquetry_fit as tr
import threader2_run as u
from threader2_run import torch,read,save,fit,sha,SHORTER,pin,rows,old


def scripts():
    return {**tr.code(),**u.names(),**{n:sha(Path(__file__).with_name(n+".py"))for n in
                 ("marquetry_read","marquetry_say","marquetry_sums","marquetry_measure","latchkey_cell","latchkey_say")}}


def path(home,i,method):
    assert i in (1,2,3)and method in w.FITS
    d=tr.path(home,i)/("full_"+method)
    assert d==d.resolve()
    d.mkdir(parents=True,exist_ok=True)
    return d


def act(home,out,i,a):
    gate,=rows("admission","marquetry")
    assert gate["admit"]==1
    source="return"if a=="cut"else a
    t,key=u.actor(home,out,i,"rc"if a=="earlier"else "parent")
    if a=="earlier":
        gate,=[q for q in rows("runs","latchkey")if q["seed"]==i and q["arm"]=="rc"]
        assert fit.fingerprint(t.net.threader.state_dict())==gate["model"]
        return t,dict(original=key,fit=gate["model"],model=key["model"],n=key["parameters"],parity=key["probe"])
    layer,paper=tr.load(home,i,source,"cuda")
    spec,=[q for q in rows("fits","marquetry")if q["seed"]==i and q["arm"]==source]
    assert fit.fingerprint(layer.state_dict())==spec["model"]and paper["mark"]["file"]==spec["final"]
    cfg=paper["cfg"]
    assert cfg["view"]==fit.fingerprint(t.surface.body.cpu())
    assert key["parameters"]==52605951
    test=list(u.u.w.exam(t.lex,i))[:12]
    request=[q[0]for q in test]
    original,s=t.say(request,limit=SHORTER)
    attach=[v for m in (layer.command,layer.pointer,layer.detail)for v in m.parameters()]
    copies=[p.clone()for p in attach]
    for x in attach:x.zero_()
    t.net["threader"]=layer
    current,z=voice.Talk.say(t,request,limit=SHORTER,broadcast=a=="cut")
    for v,c in zip(attach,copies):v.copy_(c)
    assert current.keys()-original.keys()=={"prime","choice","location","force","score","mass"}
    assert all(current[k]==v for k,v in original.items())
    assert torch.count_nonzero(z[2])==0 and fit.fingerprint(s)==fit.fingerprint(z)
    assert fit.fingerprint(layer.state_dict())==spec["model"]
    n=sum(p.numel()for p in t.net.parameters())
    assert n==key["parameters"]+spec["parameters"]
    return t,dict(original=key,fit=spec["model"],model=fit.fingerprint(t.net.state_dict()),n=n,parity=pin(original))


def exam(author,method,reverse,watch):
    def say(text,state=None):
        if method=="earlier":return prior.Talk.say(author,text,state,limit=SHORTER)
        return voice.Talk.say(author,text,state,limit=SHORTER,broadcast=method=="cut")
    data=w.deck()
    assert pin(data)==tr.DECK
    batches={}
    for j in old.order(range(0,len(data),12),reverse):
        watch()
        block=data[j:j+12]
        pre,s=say([u[2]for u in block])
        mark=fit.fingerprint(s)
        shots={}
        for m in old.order(range(6),reverse):
            t=s
            turns=[]
            for which in ((5,6,7,8)if m==5 else (m,)):
                record,t=say([z[-1][which][0]for z in block],t)
                turns.append(record)
            shots[str(m)]=dict(answers=turns,end=fit.fingerprint(t))
            assert fit.fingerprint(s)==mark
        batches[str(j)]=dict(opening=pre,origin=mark,branches=shots)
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
    v=dict(seed=i,arm=a,model=model,records=log,limit=SHORTER,deck=tr.DECK,scripts=scripts(),
           start=ticks,steps=agent.clock.ticks-ticks,engine=str(torch.__version__))
    if back:assert v==read(folder/"exam.json")["proof"]
    watch()
    save(f,dict(proof=v,stamp=pin(v),seconds=time.monotonic()-start,
                peak=torch.cuda.max_memory_allocated(),temp=max(temps)))
    print("MARQUETRY",i,a,phase,v["steps"],pin(v)[:12],round(time.monotonic()-start,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for bit in sys.argv[4:]:
        i,m=bit.split("/")
        run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),m,sys.argv[3])
