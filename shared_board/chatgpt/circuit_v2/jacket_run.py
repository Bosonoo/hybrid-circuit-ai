"""JACKET. Cross the fitted pieces of one policy. No intermediate hints or output correction."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import frontporch_run as prior
from frontporch_run import PIN,torch,save,read,sha,pin,fingerprint,rows,LIMIT
from playhouse_read import fit,voice,DEPTH
from jacket_counts import ARMS


def scripts():
    return {**prior.scripts(),**{n:sha(Path(__file__).with_name(n+".py"))for n in
                              ("jacket_run","quarry_say","quarry_teach","bookcloth_say")}}


def folder(home,i,a):
    assert i in (1,2,3)and a in ARMS
    d=home/"v2jacket28"/(a+str(i))
    assert d==d.resolve()and all(not(f/".git").exists()for f in (d,*d.parents))
    return d


def snapshot(part):
    return {k:{name:v.detach().clone()for name,v in section.state_dict().items()}for k,section in part.items()}


def install(part,old,new,a):
    assert a in ("w000",*ARMS,"w111")and tuple(part.keys())==("writer","relay","inlet")
    for k,b in zip(part.keys(),a[1:],strict=True):
        part[k].load_state_dict((old,new)[int(b)][k],strict=True)
    return {k:fingerprint(group.state_dict())for k,group in part.items()}


def recover(home,out,i):
    net,part,opt,lex,s,cfg=fit.prepare(home,out,i,"linked","cuda",False)
    assert opt is None and not any(p.requires_grad for p in net.parameters())
    orig,linked=[prior.reference(i,a)for a in ("original","linked")]
    assert fingerprint(net.state_dict())==orig["model"]==cfg["original"]
    assert DEPTH["linked"]==12
    anchor=fit.frozen(net,part)
    old=snapshot(part)
    d=fit.place(home,i,"linked")
    early,end=[read(d/(a+".json"))for a in ("pre","fit")]
    assert early["tape"]==end["tape"][:110]and end["repeat"]==10
    assert early["cfg"]==cfg==end["cfg"]and cfg["anchor"]==anchor
    assert pin(cfg)==linked["config"]and sha(d/"fit.json")==linked["fit"]
    assert fit.restore(d,part,cfg,fit.STEPS)==end["tape"]
    assert fingerprint(net.state_dict())==linked["model"]
    new=snapshot(part)
    counts={k:sum(p.numel()for p in sec.parameters())for k,sec in part.items()}
    assert sum(counts.values())==fit.TRAIN
    before=install(part,old,new,"w000")
    assert fingerprint(net.state_dict())==orig["model"]
    after=install(part,old,new,"w111")
    assert fingerprint(net.state_dict())==linked["model"]and all(before[k]!=after[k]for k in after)
    assert fit.frozen(net,part)==anchor
    return net,lex,s,part,old,new,dict(old=orig["model"],new=linked["model"],anchor=anchor,
                                         counts=counts,before=before,after=after,lesson=linked["fit"])


@torch.no_grad()
def run(home,out,i,phase,arms=ARMS):
    assert phase in ("exam","repeat")
    rev=phase=="repeat"
    start=time.monotonic()
    fit.old.status(home,start)
    net,lex,s,part,old,new,ref=recover(home,out,i)
    setup=time.monotonic()-start
    for a in (arms[::-1]if rev else arms):
        d=folder(home,i,a)
        d.mkdir(parents=True,exist_ok=True)
        f=d/(phase+".json")
        if f.is_file():
            loaded=read(f)
            assert pin(loaded["proof"])==loaded["stamp"]and loaded["proof"]["scripts"]==scripts()
            assert loaded["proof"]["source"]==ref
            if rev:assert loaded["proof"]==read(d/"exam.json")["proof"]
            continue
        began=time.monotonic()
        temps=[]
        def watch():
            temps.append(fit.old.status(home,began))
            assert time.monotonic()-began+setup<3600 and torch.cuda.max_memory_allocated()<6.5*2**30
            assert sum(p.stat().st_size for p in d.parent.rglob("*")if p.is_file())<1536*2**20
        watch()
        groups=install(part,old,new,a)
        assert fit.frozen(net,part)==ref["anchor"]
        ident=fingerprint(net.state_dict())
        assert ident not in (ref["old"],ref["new"])
        actor=voice.Talk(net,lex,s,fit.PORT,DEPTH["linked"])
        before=actor.clock.ticks
        logs=prior.examine(actor,rev,watch)
        assert fingerprint(net.state_dict())==ident
        proof=dict(seed=i,arm=a,limit=LIMIT,deck=PIN,model=ident,source=ref,groups=groups,
                   parent=pin(ref),engine=str(torch.__version__),scripts=scripts(),ticks=actor.clock.ticks-before,logs=logs)
        if rev:assert proof==read(d/"exam.json")["proof"]
        del actor
        watch()
        save(f,dict(proof=proof,stamp=pin(proof),setup=setup,seconds=time.monotonic()-began,
                    peak=torch.cuda.max_memory_allocated(),warm=max(temps)))
        print("JACKET",i,a,phase,proof["ticks"],pin(logs)[:12],round(time.monotonic()-began,1),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    reverse=sys.argv[3]=="repeat"
    for val in (sys.argv[4:][::-1]if reverse else sys.argv[4:]):
        run(Path(sys.argv[1]),Path(sys.argv[2]),int(val),sys.argv[3])
