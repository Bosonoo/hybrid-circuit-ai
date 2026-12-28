"""CARTPATH. Force the examiner's draft only in discarded copies, always release the entire ending."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sparekey_live as ref
import cartpath_cases as cases
from sparekey_live import torch,fingerprint,train,pin,read,save,sha,rows,fit,deck,LIMIT,DECK
from switchplate_say import recent,freeze
from switchplate_run import order
from cartpath_cases import ARMS,prefix

CONF="b05f28a3882a0289d5380c93e2e2cff180b7f35a5cde6f30e99686577bf24866"


def code():
    return dict(parent=pin(ref.code()),drafts=sha(Path(cases.__file__)),run=sha(Path(__file__)))


def place(h,i):
    assert h.resolve()==h and i in (1,2,3)
    p=h/"v2cartpath28"/str(i)
    assert p.resolve()==p and not any((q/".git").exists()for q in (p,*p.parents))
    return p


def confirm(h,i):
    p=ref.place(h,i,"need")
    a,b=(read(p/(key+".json"))for key in ("exam","repeat"))
    z=a["proof"]
    row,=[r for r in rows("runs","sparekeylive")if r["seed"]==i and r["arm"]=="need"]
    assert z==b["proof"]and row["exam"]==a["stamp"]==b["stamp"]==pin(z)
    assert sha(p/"repeat.json")==row["repeat"]and z["code"]==ref.code()
    assert z["seed"]==i and z["deck"]==DECK and z["limit"]==LIMIT and z["model"]["model"]==row["model"]
    return z


def signals(t,lines,previous,source):
    body,bank,past=previous
    ck=t.clock
    ck.current.zero_()
    _,state=ck.advance([[1,*t.lex.ids(line),3]for line in lines],body)
    assert freeze(state)==source["tape"]["start"]
    features=tuple(x.to(state.device)for x in t.surface.lines(lines))
    after,(keys,mode),_,kept,prime,_,_,extra=t.signals(t.net,t.net.threader,bank,features,past)
    drive=t.drive(keys,features,extra)
    assert freeze(after)==source["bank"]and freeze(drive)==source["drive"]and freeze(prime)==source["prime"]
    assert freeze(keys)==source["signals"]
    ck.current.copy_(drive[:,None])
    ck.x.fill_(2)
    first=ck.one().clone()
    ck.ticks+=1
    assert freeze(first[:,4096:].clone())==source["marker"]
    return drive,after,kept,keys,mode,prime,first,ck.v.clone()


def finish(t,shared,drafts):
    """Same relay as SWITCHPLATE. A frame is replaced only while it is part of the draft."""
    ck=t.clock
    net=t.net
    drive,after,kept,keys,mode,prime,first,v=shared
    raw=first[:,:4096]
    body=first[:,4096:].clone()
    ck.buf.copy_(body)
    ck.v.copy_(v)
    live=torch.ones(len(body),device=body.device,dtype=torch.bool)
    last=torch.full_like(live,2,dtype=torch.long)
    trace=raw.new_zeros(len(body),15)
    assert len(drafts)==len(body)
    force=[list(t.lex.ids(x))for x in drafts]
    assert all(len(line)<LIMIT and t.lex.decode(line).strip()==message and
               all(x>=8 and t.lex.legal[x]for x in line)for line,message in zip(force,drafts,strict=True))
    fixed=torch.tensor([x+[-1]*(LIMIT-len(x))for x in force],dtype=torch.long,device=body.device)
    frames=[]
    ok=True
    for j in range(LIMIT):
        z,branches,current=recent.advance(net,ck.v,raw,last,keys,mode,trace)
        if not j:
            branches=branches+prime
            z=recent.project(net.relay,branches,raw,keys)
            current=branches.softmax(1)[:,2:]
        ok=ok&torch.isfinite(z).all()
        trace=torch.where(live[:,None],current,trace)
        candidate=z.masked_fill(~t.allowed,-torch.inf).argmax(1)
        proposed=z.argmax(1)
        selected=torch.where(fixed[:,j]>=0,fixed[:,j],candidate)
        frame=torch.stack((selected,proposed,candidate,branches.argmax(1),raw.argmax(1)),1)
        frames.append(torch.where(live[:,None],frame,-1))
        ck.x[:,0].copy_(selected)
        keep=selected.ge(8)&live
        ck.current.copy_((drive*keep[:,None]).unsqueeze(1))
        value=ck.one()
        body=torch.where(live[:,None],value[:,4096:],body)
        ck.buf.copy_(body)
        raw=value[:,:4096]
        ck.ticks+=1
        live&=selected!=3
        trace=trace*live[:,None]
        last=selected
        if not live.any():break
    assert ok and body.isfinite().all()
    seq,attempt,decision,branch,solo=torch.stack(frames,-1).cpu().unbind(1)
    return dict(prefix=pin(force),ids=seq.tolist(),attempt=attempt.tolist(),decision=decision.tolist(),
         branch=branch.tolist(),solo=solo.tolist(),body=freeze(body),end=fingerprint((body,after,kept)))


def compare(u,b):
    ref0=b["output"]
    assert u["ids"]==u["decision"]==ref0["tape"]["ids"]and u["body"]==ref0["tape"]["end"]
    assert u["attempt"]==ref0["attempt"]and u["branch"]==ref0["routes"]and u["solo"]==ref0["solo"]
    assert u["end"]==b["saved"]


@torch.no_grad()
def run(h,out,i,phase):
    assert phase in ("exam","repeat")and cases.check()==CONF
    rev=phase=="repeat"
    dest=place(h,i)
    dest.mkdir(exist_ok=True,parents=True)
    path=dest/f"{phase}.json"
    ref0=confirm(h,i)
    started=time.monotonic()
    temp=[]
    def watch():
        temp.append(fit.guard(h,started))
        assert sum(u.stat().st_size for u in dest.parent.rglob("*")if u.is_file())<2**30
    watch()
    cfg=dict(seed=i,model=ref0["model"]["model"],source=pin(ref0),draft=CONF,engine=str(torch.__version__),
             limit=LIMIT,deck=DECK,code=code())
    if path.exists():
        receipt=read(path)
        assert receipt["proof"]["cfg"]==cfg and receipt["stamp"]==pin(receipt["proof"])
        return
    t,meta,_=ref.prepare(h,out,i,"need",ref.confirm(h,i,"need"),rev,watch)
    assert meta==ref0["model"]
    start=t.clock.ticks
    data={}
    for b in order(range(4,8),rev):
        u=deck()[12*b:12*(b+1)]
        s=ref0["data"][str(b)]
        opening,initial=t.say([z[5]for z in u],limit=LIMIT)
        assert s["opening"]==opening and s["before"]==fingerprint(initial)
        demo,old=t.say([z[8]["split"][0]for z in u],initial,limit=LIMIT)
        key=s["cases"]["split"]
        assert [demo]==key["prefix"]and fingerprint(old)==key["initial"]
        shared=signals(t,[z[8]["split"][1]for z in u],old,key["output"])
        checkpoint=fingerprint(shared)
        group={}
        for mode in ("free",*order(ARMS[1:],rev)):
            watch()
            record=finish(t,shared,[prefix(z,mode)for z in u])
            if mode=="free":compare(record,key)
            assert checkpoint==fingerprint(shared)and fingerprint(old)==key["initial"]
            group[mode]=record
        data[str(b)]=dict(shared=checkpoint,replies=group)
    assert cfg["model"]==fingerprint(t.net.state_dict())
    proof=dict(cfg=cfg,data=data,ticks=t.clock.ticks-start)
    if rev:assert proof==read(dest/"exam.json")["proof"]
    stamp=pin(proof)
    watch()
    save(path,dict(proof=proof,stamp=stamp,temp=max(temp),peak=torch.cuda.max_memory_allocated(),
                   seconds=time.monotonic()-started))
    print("CARTPATH",phase,i,stamp[:12],proof["ticks"],round(time.monotonic()-started,1),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for s in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(s),sys.argv[3])
