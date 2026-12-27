"""ECHOQUILL. Feedback interventions on an independently replayed KEYSTONE history."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import keystone_read as prior
from keystone_read import torch,fit,sha,rows,read,save,act,fingerprint,LIMIT,w,old
from bookcloth_say import subject,recent,freeze
from echoquill_cases import pin,deck,PIN,ARMS,MODES,matrix,assignment,active


def scripts():
    return {**prior.scripts(),**{k:sha(Path(__file__).with_name(k+".py"))for k in
             ("echoquill_run","echoquill_cases","keystone_mask")}}


def path(home,i,arm):
    assert home.resolve()==home and home.is_dir()and i in (1,2,3)and arm in ARMS
    d=home/"v2echoquill27"/(arm+str(i))
    assert d.resolve()==d and not any((p/".git").exists()for p in (d,*d.parents))
    return d


def replay(home,i,a):
    src,=[r for r in rows("writers","keystone")if r["seed"]==i and r["arm"]==a]
    d=prior.path(home,i,a)
    x=read(d/"exam.json")
    y=read(d/"repeat.json")
    v=x["proof"]
    assert sha(d/"repeat.json")==src["repeat"]and y["proof"]==v
    assert x["stamp"]==y["stamp"]==src["exam"]==pin(v)and v["scripts"]==prior.scripts()
    assert v["seed"]==i and v["arm"]==a and v["model"]["model"]==src["model"]
    assert v["deck"]==PIN==pin(deck())and v["limit"]==LIMIT==128
    return v


def fork(self,lines,previous,plan,tapes,trial,expected,terminal):
    """Free after the announcement. Adapted from the original bookcloth_say loop."""
    assert trial in MODES and len(lines)==len(tapes)==len(plan)==12
    variant,limit="both",LIMIT
    ck=self.clock
    net=self.net
    if previous is None:
        body=None
        bank=net.floor.initial(len(lines))
        past=subject.empty(bank)
    else:body,bank,past=previous
    assert past.shape==(len(lines),64+subject.ADDED)
    prefix=[([0]if previous is None else [])+[1,*self.lex.ids(s),3]for s in lines]
    ck.current.zero_()
    _,state=ck.advance(prefix,body)
    start=freeze(state)
    features=tuple(x.to(state.device)for x in self.surface.lines(lines))
    layer=net.threader if "threader" in net else None
    after,(signals,mode),(_,_,query),kept,prime,marks,gain=subject.contact(net.floor,layer,bank,features,past,variant)
    assert torch.isfinite(mode).all()and after.abs().max()<=1.
    use=True
    drive=net.inlet(signals,features,self.arm)
    assert torch.isfinite(drive).all()
    ck.current.copy_(drive[:,None])
    ck.x.fill_(2)
    result=ck.one()
    raw=result[:,:4096]
    state=result[:,4096:].clone()
    marker=freeze(state)
    ck.buf.copy_(state)
    ck.ticks+=1
    live=torch.ones(len(lines),dtype=torch.bool,device=state.device)
    last=torch.full_like(live,2,dtype=torch.long)
    bad=torch.zeros_like(last)
    margin=torch.zeros_like(last)
    tape=[]
    finite=torch.isfinite(signals).all()
    trace=raw.new_zeros(len(lines),15)
    assert "treadle"in net and net.treadle.arm=="carry"
    assert kept.isfinite().all() and kept[:,:64].norm(dim=-1).max()<=1.0001 and kept[:,64:].abs().max()<=1.0001
    if prime is not None:assert prime.isfinite().all()
    old,new,change,release,twin=matrix(plan,tapes)
    def replay(v):return torch.tensor(v,device=state.device).T.contiguous()
    controlled,exchange=replay(old),replay(new)
    edit,open_port=replay(change).bool(),replay(release).bool()
    ids=torch.tensor(twin,device=state.device)
    donor=drive.index_select(0,ids)
    if trial=="sham":donor=drive.clone()
    proposals=[]
    for k in range(limit):
        if "treadle" in net:
            z,branches,current=recent.advance(net,ck.v,raw,last,signals,mode,trace)
            if k==0:
                inherited=net.relay(ck.v,raw,last,signals,mode,use)
                assert torch.equal(z,inherited[0]) and torch.equal(branches,inherited[1])
                if prime is not None:
                    branches=branches+prime
                    z=recent.project(net.relay,branches,raw,signals)
                    current=branches.softmax(1)[:,2:]
            trace=torch.where(live[:,None],current,trace)
        else:
            z,branches=net.relay(ck.v,raw,last,signals,mode,use)
        finite=finite&torch.isfinite(z).all()
        unmasked=z.argmax(1)
        bad+=live&~self.allowed[unmasked]
        scored=z.masked_fill(~self.allowed,-torch.inf)
        best=scored.topk(2,1).values
        margin+=live&((best[:,0]-best[:,1])<=1.e-6)
        best_token=scored.argmax(1)
        proposals.append(torch.where(live,best_token,-1))
        tok=torch.where(controlled[k]>=0,controlled[k],best_token)
        give=torch.where(edit[k],exchange[k],tok)
        frame=torch.stack((tok,unmasked,branches.argmax(1),raw.argmax(1)),1)
        tape.append(torch.where(live[:,None],frame,-1))
        ck.x[:,0].copy_(give if trial in ("body","echo","combined")else tok)
        keep=tok.ge(8)&live
        applied=(torch.where(open_port[k,:,None],donor,drive)
                 if trial in ("continuous","combined","sham")else drive)
        ck.current.copy_((applied*keep[:,None]).unsqueeze(1))
        result=ck.one()
        state=torch.where(live[:,None],result[:,4096:],state)
        ck.buf.copy_(state)
        raw=result[:,:4096]
        ck.ticks+=1
        live&=tok!=3
        trace=trace*live[:,None]
        last=give if trial in ("last","echo","combined")else tok
        if not live.any():break
    assert finite and torch.isfinite(state).all()
    chosen,attempt,routes,solo=torch.stack(tape,-1).cpu().unbind(1)
    candidate=torch.stack(proposals,-1).cpu().tolist()
    steps=chosen.tolist()
    bare=attempt.tolist()
    checksum=fingerprint((state,after,kept))
    assert start==expected["tape"]["start"]and marker==expected["marker"]
    assert freeze(after)==expected["bank"]and freeze(signals)==expected["signals"]
    assert freeze(drive)==expected["drive"]and freeze(query)==expected["input"]
    if trial=="sham":
        assert steps==tapes==candidate and bare==expected["attempt"]
        assert routes.tolist()==expected["routes"]and solo.tolist()==expected["solo"]
        assert bad.tolist()==expected["tape"]["bad"]and checksum==terminal
    for j,p in enumerate(plan):
        left=active(tapes[j])
        alt=active(steps[j])
        if p["word"]:
            h=p["period"]+1
            begin=p["start"]+1
            assert alt[:h]==left[:h]
            assert candidate[j][:begin]==left[:begin]and bare[j][:begin]==expected["attempt"][j][:begin]
            assert candidate[j][h:]==steps[j][h:]
        else:
            assert alt==left==active(candidate[j])
            assert [x for x in bare[j]if x>=0]==[x for x in expected["attempt"][j]if x>=0]
    return dict(ids=steps,proposal=candidate,raw=bare,drive=freeze(applied),bad=bad.tolist(),
                ties=margin.tolist(),end=checksum,body=freeze(state))


@torch.no_grad()
def run(home,out,i,a,phase):
    assert phase in ("exam","repeat")
    rev=phase=="repeat"
    d=path(home,i,a)
    d.mkdir(exist_ok=True,parents=True)
    dest=d/(phase+".json")
    target=replay(home,i,a)
    if dest.exists():
        z=read(dest)
        assert z["proof"]["source"]==pin(target)and z["proof"]["scripts"]==scripts()
        assert pin(z["proof"])==z["stamp"]
        if rev:assert z["proof"]==read(d/"exam.json")["proof"]
        return
    started=time.monotonic()
    ts=[]
    def watch():
        ts.append(fit.guard(home,started))
        assert torch.cuda.max_memory_allocated()<6.5*2**30
    watch()
    actor,model=act(home,out,i,a)
    assert target["model"]==model
    ticks=actor.clock.ticks
    records={}
    for k in old.order(range(0,48,12),rev):
        watch()
        sample=deck()[k:k+12]
        prior_record=target["records"][str(k)]["both"]
        origin=None
        for j in range(4):
            message,origin=actor.say([r[0][j]for r in sample],origin,limit=LIMIT,variant="both")
            assert message==prior_record["opening"][j]
        proof=fingerprint(origin)
        assert proof==prior_record["origin"]
        lines=[r[1][w.BRANCH.index("story")]for r in sample]
        expected=prior_record["branches"]["story"]
        before,end=actor.say(lines,origin,limit=LIMIT,variant="both")
        assert before==expected["log"]and fingerprint(end)==expected["end"]
        tapes=before["tape"]["ids"]
        plan=assignment(actor.lex,tapes)
        row={}
        for name in old.order(MODES,rev):
            watch()
            row[name]=fork(actor,lines,tuple(z.clone()for z in origin),plan,tapes,name,before,expected["end"])
            assert fingerprint(origin)==proof
        records[str(k)]=dict(opening=proof,normal=pin(before),plan=plan,data=row)
        print("ECHOQUILL",i,a,phase,k,round(time.monotonic()-started,1),flush=True)
    watch()
    assert fingerprint(actor.net.state_dict())==model["model"]
    p=dict(seed=i,arm=a,model=model["model"],source=pin(target),deck=PIN,scripts=scripts(),
           ticks=actor.clock.ticks-ticks,records=records,engine=str(torch.__version__))
    if rev:assert p==read(d/"exam.json")["proof"]
    save(dest,dict(proof=p,stamp=pin(p),seconds=time.monotonic()-started,temp=max(ts),
                   peak=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for tag in sys.argv[4:]:
        i,a=tag.split("/")
        run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),a,sys.argv[3])
