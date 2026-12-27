"""FIRSTBAR. Fixed-trajectory diagnosis only. No reply or device is driven by this experiment."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import foyer_read as archive
import firstbar_cases as c
from foyer_read import torch,read,save,pin,rows,sha,fingerprint,fit
from firstbar_cases import deck,BRANCH,ARMS,PAIRS,KINDS
from bookcloth_say import freeze,subject,recent

DECK="3c6ba5e95ee4a8c02695a002f8a178f71ba39969ca3cbb9b66e836ff5552233f"


def scripts():
    return {**archive.scripts(),**{k:sha(Path(__file__).with_name(k+".py"))for k in ("firstbar_cases","firstbar_run")}}


def path(home,i,a):
    assert a in ARMS and i in (1,2,3)
    dest=home/"v2firstbar28"/(a+str(i))
    assert dest==dest.resolve()and not any((x/".git").exists()for x in (dest,*dest.parents))
    return dest


def original(home,i,a):
    r,=[x for x in rows("writers","foyer")if x["seed"]==i and x["arm"]==a]
    g,=[x for x in rows("runs","foyer")if x["seed"]==i and x["arm"]==a]
    d=archive.path(home,i,a)
    x,y=[read(d/f"{k}.json")for k in ("exam","repeat")]
    v=x["proof"]
    assert y["proof"]==v and pin(v)==x["stamp"]==y["stamp"]==r["exam"]==g["exam"]
    assert r["repeat"]==sha(d/"repeat.json")and v["scripts"]==archive.scripts()
    assert g["events"]==pin(v["events"])and v["model"]["model"]==r["model"]
    return v


def region(ck):
    assert ck.layout[-2][-1]==128 and ck.buf.size(1)==28325
    end=ck.buf.size(1)-sum(ck.layout[-1])
    start=end-128
    assert start==sum(sum(g)for g in ck.layout[:-2])+sum(ck.layout[-2][:-1])
    return slice(start,end)


def exchange(body,other,section,method):
    assert method in KINDS
    fresh=body if method=="own"else body.clone()
    if method=="swap":fresh[:,section]=other[:,section]
    if method=="blank":fresh[:,section]=0.
    assert torch.equal(fresh[:,:section.start],body[:,:section.start])
    assert torch.equal(fresh[:,section.stop:],body[:,section.stop:])
    if method=="swap":assert torch.equal(fresh[:,section],other[:,section])
    return fresh


def beginning(t,previous,messages,expected):
    # Neither requested topic, answer, ordering nor candidate prefix enters here.
    ck,net=t.clock,t.net
    body,bank,past=previous
    lines=[[1,*t.lex.ids(x),3]for x in messages]
    ck.current.zero_()
    _,s=ck.advance(lines,body)
    assert freeze(s)==expected["tape"]["start"]
    seen=tuple(x.to(s.device)for x in t.surface.lines(messages))
    memory,(signal,mode),(_,_,query),kept,prime,marks,gain=subject.contact(
                net.floor,net.threader,bank,seen,past,"both")
    drive=net.inlet(signal,seen,t.arm)
    for key,value in (("drive",drive),("input",query),("bank",memory),("signals",signal),
               ("subject",kept[:,:64]),("trace_word",kept[:,64:]),("prime",prime)):
        assert freeze(value)==expected[key]
    assert prime is not None and torch.isfinite(prime).all()
    return s,drive,signal,mode,prime


def read_prefix(t,inputs,other,exam,method,prefix):
    ck,net=t.clock,t.net
    body,drive,signal,mode,prime=inputs
    section=region(ck)
    s=exchange(body,other,section,method)
    ck.current.copy_(drive[:,None])
    ck.buf.copy_(s)
    ck.x.fill_(2)
    n=len(prefix)
    device=drive.device
    lengths=torch.tensor([len(q)for q in prefix],device=device)
    width=max(map(len,prefix))
    known=torch.tensor([list(p)+[8]*(width-len(p))for p in prefix],device=device)
    trace=drive.new_zeros(n,15)
    submitted=drive.new_zeros(n,4096)
    whole=torch.zeros_like(submitted)
    final=torch.zeros_like(s)
    for k in range(width+1):
        data=ck.one()
        ck.ticks+=1
        raw=data[:,:4096]
        after=data[:,4096:]
        ck.buf.copy_(after)
        last=ck.x[:,0]
        z,branches,current=recent.advance(net,ck.v,raw,last,signal,mode,trace)
        if k==0:
            branches=branches+prime
            z=recent.project(net.relay,branches,raw,signal)
            current=branches.softmax(1)[:,2:]
            if method in ("own","sham"):
                assert freeze(after)==exam["marker"]
                assert z.argmax(1).tolist()==[q[0]for q in exam["attempt"]]
                assert z.masked_fill(~t.allowed,-torch.inf).argmax(1).tolist()==[q[0]for q in exam["tape"]["ids"]]
        live=lengths==k
        submitted=torch.where(live[:,None],z,submitted)
        whole=torch.where(live[:,None],raw,whole)
        final=torch.where(live[:,None],after,final)
        trace=current
        if k<width:ck.x[:,0].copy_(known[:,k])
    assert torch.equal(s[:,section],final[:,section])
    assert torch.isfinite(submitted).all()and torch.isfinite(whole).all()
    return torch.stack((whole,submitted),1).cpu(),freeze(final)


def numbers(z,good,bad,mask):
    x=z.double()
    p=x[mask].log_softmax(0)
    d=float(x[good]-x[bad])
    high=float(x[mask].max())
    return dict(margin=round(d*1.e8),win=int(d>1.e-5),loss=int(d< -1.e-5),
          rank=1+int((x[mask]>x[good]+1.e-5).sum()),sole=int((x[mask]>=x[good]-1.e-5).sum()==1),
          behind=round((high-float(x[good]))*1.e8),best=int(x.masked_fill(~mask,-torch.inf).argmax()),
          nats=round(float(x[mask].logsumexp(0)-x[good])*1.e8),
          halt=round(float((x[3]-x[mask].logsumexp(0)).exp())*1.e10),
          entropy=round(float(-(p.exp()*p).sum())*1.e8))


@torch.no_grad()
def run(home,out,i,a,phase):
    assert phase in ("exam","repeat")
    rev=phase=="repeat"
    def order(q):return list(q)[::-1]if rev else q
    began=time.monotonic()
    d=path(home,i,a)
    d.mkdir(parents=True,exist_ok=True)
    f=d/(phase+".json")
    old=original(home,i,a)
    if f.exists():
        r=read(f)
        assert r["digest"]==pin(r["proof"])and r["proof"]["files"]==scripts()and r["proof"]["exam"]==pin(old)
        if rev:assert r["proof"]==read(d/"exam.json")["proof"]
        return
    temps=[]
    def guard():
        temps.append(fit.guard(home,began))
        assert sum(p.stat().st_size for p in d.parent.rglob("*")if p.is_file())<2**30
        assert time.monotonic()-began<3600 and torch.cuda.max_memory_allocated()<6.5*2**30
    guard()
    t,model=archive.act(home,out,i,a)
    assert model==old["model"]and pin(c.cases(t.lex))==DECK
    held=region(t.clock)
    allowed=t.allowed.cpu()
    results={}
    for k in order((0,12)):
        block=deck()[k:k+12]
        obs=old["events"][str(k)]
        received,s=t.say([r[0]for r in block],None,limit=128,variant="both")
        assert received==obs["received"]and fingerprint(s)==obs["anchor"]
        memory={}
        for q in order(range(8)):
            past=obs["tasks"][BRANCH[q]]["output"]
            memory[q]=beginning(t,s,[r[2][q][0]for r in block],past)
        assert fingerprint(s)==obs["anchor"]
        for h in order(range(len(PAIRS))):
            checks=[c.pair(t.lex,j,h)for j in range(k,k+12)]
            prefix=[x["prefix"]for x in checks]
            for direction in order(range(2)):
                current,rival=PAIRS[h][::(-1 if direction else 1)]
                name=BRANCH[current]
                start=memory[current]
                other=memory[rival][0]
                point=obs["tasks"][name]["output"]
                snapshot=fingerprint(start)
                diff=(start[0][:,held]-other[:,held]).square().mean(1).sqrt().tolist()
                precise={}
                for method in order(KINDS):
                    guard()
                    r,state=read_prefix(t,start,other,point,method,prefix)
                    precise[method]=freeze(r),state
                    if method=="sham":continue
                    for b,x in enumerate(checks):
                        yes,no=x["choices"][::(-1 if direction else 1)]
                        for position,level in enumerate(("raw","final")):
                            row=dict(seed=i,arm=a,j=k+b,pair=h,side=direction,group=x["group"],branch=name,
                                  method=method,level=level,lead=len(prefix[b]),given=pin(prefix[b]),
                                  case=pin(x),yes=yes,no=no,internal=round(diff[b]*1.e9),
                                  state=state,distribution=freeze(r[b,position]),**numbers(r[b,position],yes,no,allowed))
                            results[k+b,h,direction,method,level]=row
                assert precise["sham"]==precise["own"]and fingerprint(start)==snapshot
        assert fingerprint(s)==obs["anchor"]
    assert len(results)==2016 and fingerprint(t.net.state_dict())==model["model"]
    data=[results[k]for k in sorted(results)]
    proof=dict(seed=i,arm=a,files=scripts(),model=model["model"],deck=DECK,exam=pin(old),
               events=pin(old["events"]),ticks=t.clock.ticks,items=data)
    if rev:assert proof==read(d/"exam.json")["proof"]
    guard()
    save(f,dict(proof=proof,digest=pin(proof),seconds=time.monotonic()-began,
                  peak=torch.cuda.max_memory_allocated(),warm=max(temps)))
    print("FIRSTBAR",i,a,phase,len(data),pin(proof)[:12],flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for arg in (sys.argv[4:][::-1]if sys.argv[3]=="repeat"else sys.argv[4:]):
        i,a=arg.split("/")
        run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),a,sys.argv[3])
