"""SPLICE. Stepwise probability and recurrent voltage audit on a matched prefix."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import bookcloth_read as b
from bookcloth_read import voice,torch,LIMIT,w,pin,fit,old,read,save,sha,rows,act
from bookcloth_say import subject,recent,freeze
import splice_cases as world


def scripts():
    return {**b.scripts(),**{k:sha(Path(__file__).with_name(k+".py"))for k in
             ("splice_run","splice_cases")}}


def path(home,i):
    assert home.resolve()==home and home.is_dir()
    assert i in (1,2,3)and not any((p/".git").exists()for p in (home,*home.parents))
    d=home/"v2splice27"/str(i)
    assert d.resolve()==d
    return d


def replay(home,i):
    src,=[x for x in rows("writers","bookcloth")if x["seed"]==i and x["arm"]=="rc"]
    d=b.path(home,i,"rc")
    lesson=read(d/"exam.json")
    found=lesson["proof"]
    assert sha(d/"repeat.json")==src["repeat"]and found==read(d/"repeat.json")["proof"]
    assert lesson["stamp"]==src["exam"]==pin(found)and found["scripts"]==b.scripts()
    assert found["model"]["model"]==src["model"]and found["deck"]==world.PIN
    return src,found["records"]


def fork(state,mode):
    if mode=="donor":
        past=state[2]
        return (*state[:2],past[torch.arange(len(past),device=past.device)^1])
    if mode=="sham":return tuple(t.clone()for t in state)
    return state


def guided(actor,prefix,history,lines,variant):
    """Replay the actual Both prefix. Never call this on a free generation branch."""
    net,ck=actor.net,actor.clock
    body,bank,past=history
    assert ck.layout[:12]==[(640,640)]*12
    x=[[1,*actor.lex.ids(msg),3]for msg in lines]
    ck.current.zero_()
    _,state=ck.advance(x,body)
    seen=tuple(s.to(state.device)for s in actor.surface.lines(lines))
    _,(sig,mode),_,_,prime,_,gain=subject.contact(net.floor,net.threader,bank,seen,past,variant,check=True)
    drive=net.inlet(sig,seen,actor.arm)
    ck.current.copy_(drive[:,None])
    ck.x.fill_(2)
    data=ck.one()
    raw=data[:,:4096]
    ck.buf.copy_(data[:,4096:])
    ck.ticks+=1
    last=torch.full((12,),2,dtype=torch.long,device=state.device)
    trace=raw.new_zeros(12,15)
    ref=torch.tensor(prefix,device=state.device,dtype=torch.long)
    keep=torch.ones(12,device=state.device,dtype=torch.bool)
    prob=[]
    volts=[]
    bad=[]
    for j,token in enumerate(ref.unbind(1)):
        z,mix,new=recent.advance(net,ck.v,raw,last,sig,mode,trace)
        if not j:
            mix=mix+prime
            z=recent.project(net.relay,mix,raw,sig)
            new=mix.softmax(1)[:,2:]
        trace=torch.where(keep[:,None],new,trace)
        bad.append(z.argmax(1))
        prob.append(z.masked_fill(~actor.allowed,-torch.inf).softmax(1))
        volts.append(ck.buf[:,:15360].view(12,12,2,640)[:,:,0,:].clone())
        if j+1==ref.size(1):break
        last=token.clamp_min(3)
        ck.x[:,0].copy_(last)
        ck.current.copy_((drive*(last.ge(8)&keep)[:,None]).unsqueeze(1))
        data=ck.one()
        ck.buf.copy_(torch.where(keep[:,None],data[:,4096:],ck.buf))
        raw=data[:,:4096]
        ck.ticks+=1
        keep=keep&last.ne(3)
        trace=trace*keep[:,None]
    p=torch.stack(prob,1)
    h=torch.stack(volts,1)
    assert torch.isfinite(p).all()and torch.isfinite(h).all()and torch.isfinite(drive).all()
    return dict(prob=p,raw=torch.stack(bad,1),volt=h,drive=drive,gain=gain,sig=sig)


def units(x):return round(1.e6*x)


def first(items,cut):
    return next((k for k,n in enumerate(items)if n>cut),-1)


def measure(ref,out,expected,deck,lex,same):
    x,y=out["prob"],ref["prob"]
    distance=(x-y).abs().sum(-1)*.5
    layers=(out["volt"]-ref["volt"]).square().mean(-1).sqrt()
    gap=(out["drive"]-ref["drive"]).square().mean(-1).sqrt()
    drive=out["drive"].square().mean(-1).sqrt()
    ids=torch.tensor(expected["tape"]["ids"],device=x.device)
    mask=ids>=0
    if same:
        assert torch.equal(ids[mask],x.argmax(-1)[mask])
        assert torch.equal(out["raw"][mask],torch.tensor(expected["attempt"],device=x.device)[mask])
        assert freeze(out["sig"])==expected["signals"]and freeze(out["drive"])==expected["drive"]
        assert not distance.any()and not layers.any()and not gap.any()
    entropy=-(x*x.clamp_min(1.e-38).log()).sum(-1)
    target=x.gather(-1,ids.clamp_min(0).unsqueeze(-1)).squeeze(-1)
    base=torch.stack((distance,entropy,target,x[:,:,3],x.amax(-1),x.argmax(-1).ne(ids).float()),-1)
    measures=base.cpu().tolist()
    matrix=layers.cpu().tolist()
    a,b,c=gap.cpu().tolist(),drive.cpu().tolist(),out["gain"].flatten().cpu().tolist()
    tables=[]
    for j,(_,_,roles,_)in enumerate(deck):
        seq=[v for v in expected["tape"]["ids"][j]if v>=0]
        n=len(seq)
        landmarks=world.find(lex,seq,roles)
        classes,tool=world.choices(lex,roles,seq,landmarks)
        values=measures[j][:n]
        probs=x[j,:n].cpu()
        levels=matrix[j][:n]
        top=[max(row[:11])for row in levels]
        assert max(top)==0
        early=first([r[0]for r in values],1.e-4)
        hidden=first([r[-1]for r in levels],1.e-6)
        flip=first([r[-1]for r in values],.5)
        details={}
        for name,k in landmarks.items():
            if k<0:continue
            tv,ent,own,stop,lead,diff=values[k]
            p,q=(float(probs[k,v].sum())for v in classes)
            details[name]=dict(at=k,tv=units(tv),entropy=units(ent),own=units(own),stop=units(stop),
                   lead=units(lead),shift=int(diff),verb=units(p),rival=units(q),margin=units(p-q),
                   last=units(levels[k][-1]),before=units(top[k]))
        opt={}
        if tool is not None:
            t,u,v=tool
            opt=dict(at=t,right=units(float(probs[t,u])),other=units(float(probs[t,v])))
        tables.append(dict(n=n,tv=early,hidden=hidden,flip=flip,drive=units(b[j]),gain=units(c[j]),
           delta=units(a[j]),below=units(max(top)),compare=opt,sites=details,
           probs=freeze(probs),activity=freeze(out["volt"][j,:n]),signals=freeze(out["sig"][j]),
           path=[[units(k)for k in row]+[units(lev[-1])]for row,lev in zip(values,levels)]))
    return tables


@torch.no_grad()
def run(home,out,i,phase):
    assert phase in ("exam","repeat")
    d=path(home,i)
    d.mkdir(exist_ok=True,parents=True)
    dest=d/(phase+".json")
    reverse=phase=="repeat"
    if dest.exists():
        v=read(dest)
        assert v["proof"]["scripts"]==scripts()and pin(v["proof"])==v["stamp"]
        if reverse:assert v["proof"]==read(d/"exam.json")["proof"]
        return
    start=time.monotonic()
    temps=[]
    def watch():
        temps.append(fit.old.status(home,start))
        assert sum(p.stat().st_size for p in d.parent.rglob("*")if p.is_file())<2**30
        assert torch.cuda.max_memory_allocated()<6.5*2**30
    watch()
    proof,archive=replay(home,i)
    actor,model=act(home,out,i,"rc")
    assert model["model"]==proof["model"]
    cases=world.deck()
    w.check(cases)
    initial=actor.clock.ticks
    logs={}
    for start0 in old.order(range(0,48,12),reverse):
        chunk=cases[start0:start0+12]
        original=archive[str(start0)]["both"]
        state=None
        for k in range(4):
            prev,state=voice.Talk.say(actor,[r[0][k]for r in chunk],state,limit=LIMIT,variant="both")
            assert prev==original["opening"][k]
        before=fit.fingerprint(state)
        assert before==original["origin"]
        msgs=[r[1][0]for r in chunk]
        records={}
        parent=original["branches"]["story"]
        # Freeze every free branch before the first guided call.
        for key in old.order(world.KINDS,reverse):
            watch()
            mode=key if key in w.MODES else "both"
            new=fork(state,key)
            said,after=voice.Talk.say(actor,msgs,new,limit=LIMIT,variant=mode)
            records[key]=dict(free=said,end=fit.fingerprint(after))
            if key in ("both","sham","donor"):
                source=key=="donor"
                assert said==parent["donor"if source else "log"]
                assert records[key]["end"]==parent["swapped"if source else "end"]
            assert fit.fingerprint(state)==before
        main=parent["log"]
        prefix=main["tape"]["ids"]
        ref=guided(actor,prefix,state,msgs,"both")
        for key in old.order(world.KINDS,reverse):
            watch()
            mode=key if key in w.MODES else "both"
            new=fork(state,key)
            th=ref if key=="both"else guided(actor,prefix,new,msgs,mode)
            samples=measure(ref,th,main,chunk,actor.lex,key in ("both","sham"))
            records[key]["probe"]=samples
            assert fit.fingerprint(state)==before
            del th
        assert records["both"]==records["sham"]
        del ref
        logs[str(start0)]=dict(start=before,items=records)
        print("SPLICE",i,phase,start0,round(time.monotonic()-start,2),flush=True)
    assert fit.fingerprint(actor.net.state_dict())==proof["model"]
    watch()
    result=dict(seed=i,source=proof["exam"],model=proof["model"],cases=world.PIN,
        scripts=scripts(),ticks=actor.clock.ticks-initial,logs=logs,engine=str(torch.__version__))
    if reverse:assert result==read(d/"exam.json")["proof"]
    save(dest,dict(proof=result,stamp=pin(result),seconds=time.monotonic()-start,
                   peak=torch.cuda.max_memory_allocated(),temp=max(temps)))
    print("SPLICE",i,phase,pin(result)[:12],result["ticks"],round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for i in map(int,sys.argv[4:]):run(Path(sys.argv[1]),Path(sys.argv[2]),i,sys.argv[3])
