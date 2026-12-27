"""Fresh-process answer and location trials for the revised study. Text is the only input."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from farthreadr_fit import (path,ref,load,fit,torch,deck,pin,sha,fingerprint,
                            read,save,TRIAL,EXTRA,PROFILES)
import farthread_run as original

PANELS=("new","fresh","bridged","challenge")
N=(120,120,48,96)


def items(i):
    return {**deck.old.deck(i),"challenge":[("choose",s,w)for *_,s,w in deck.challenge(i)]}


def code():
    return {**original.scripts(),**{k:sha(Path(__file__).with_name(k+".py"))for k in
            ("farthreadr_run","farthreadr_cases","farthreadr_fit")}}


@torch.no_grad()
def run(home,out,i,arm,phase):
    assert phase in ("exam","repeat")and arm in PROFILES
    d=path(home,i,arm)
    d.mkdir(exist_ok=True,parents=True)
    full=items(i)
    t=time.monotonic()
    temps=[]
    def guard():
        assert sum(f.stat().st_size for f in d.iterdir()if f.is_file())<96*2**20
        temps.append(original.fit.old.status(home,t))
    guard()
    again=phase=="repeat"
    target=d/(phase+".json")
    base=ref(i)
    mark=dict(parent=base,seed=i,arm=arm,deck=pin(full),files=code(),
             limit=original.SHORTER,engine=str(torch.__version__))
    if target.exists():
        record=read(target)["proof"]
        assert record["mark"]==mark
        if again:assert record==read(d/"exam.json")["proof"]
        return
    assert tuple(full)==PANELS and tuple(map(len,full.values()))==N
    lab,identity,parent=original.source(home,i,"mixed")
    assert identity["weights"]==base["writer"]
    net,lex,s,receipt=lab.ready(home,out,i,"mixed")
    assert fingerprint(net.state_dict())==base["writer"]
    floor=net.floor
    extra=None
    lesson=None
    if arm!="parent":
        extra,lesson=load(home,i,arm,"cuda")
        net["floor"]=fit.Insert(floor,extra)
    ck=original.Talk(net,lex,s,original.fit.PORT)
    model=fingerprint(net.state_dict())
    total=sum(p.numel()for p in net.parameters())
    assert total==52605371+EXTRA*int(extra is not None)
    tables={}
    for p in original.old.order(PANELS,again):
        table={}
        for b in original.old.order(range(0,len(full[p]),12),again):
            if b%48==0:guard()
            lines=[line for kind,line,w in full[p][b:b+12]]
            # The complete free response is recorded before diagnosing site order.
            utterance,state=ck.say(lines,limit=original.SHORTER)
            f=tuple(v.to(ck.allowed.device)for v in s.lines(lines))
            logits,addr=fit.initial(floor,f)
            delta=extra(f[0],f[2])if extra is not None else torch.zeros_like(logits)
            score,local,q=fit.measures(logits,delta,addr,f[2])
            assert torch.isfinite(score).all()and torch.isfinite(local).all()
            used=net.floor.activity(f)
            assert torch.allclose(used[2],q,atol=1.e-6,rtol=0.)
            assert original.freeze(used[2])==utterance["input"]
            def ranks(z):
                # Score with full floating point. Equal scores get the same rank.
                return (z[:,None,:]>z[:,:,None]).sum(-1).tolist()
            table[str(b)]=dict(answer=utterance,after=fingerprint(state),
                             line=pin(lines),score=ranks(score),address=ranks(local))
        tables[p]=table
    guard()
    assert fingerprint(net.state_dict())==model
    proof=dict(mark=mark,model=model,coefficients=total,exam=tables,ticks=ck.clock.ticks,
               fit=pin(lesson)if lesson else "none")
    if again:assert read(d/"exam.json")["proof"]==proof
    save(target,dict(proof=proof,hash=pin(proof),seconds=time.monotonic()-t,
                     peak=torch.cuda.max_memory_allocated(),temperature=max(temps)))
    print("FARTHREADR",i,arm,phase,proof["ticks"],pin(proof)[:16],round(time.monotonic()-t,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    home,out=map(Path,sys.argv[1:3])
    for tag in sys.argv[4:]:
        n,a=tag.split("/")
        run(home,out,int(n),a,sys.argv[3])
