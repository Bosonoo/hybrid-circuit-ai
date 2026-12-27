"""FOREGO. Frozen first-decision swaps between two real continuations of one account."""
from pathlib import Path
from collections import defaultdict
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import forego_counts as mark
from forego_cases import deck,ARMS,PANELS,N,BRIEF,STAGES,c,pin
from storyfork_run import (source,read,save,sha,wire,fingerprint,Talk,patch,torch,old,
                           restore_or_record,ctl,answer,export,LIMIT)


def directory(home,i,a):
    d=home/"v2forego27"/(a+str(i))
    assert i in (1,2,3)and a in ARMS and home.resolve()==home and d==d.resolve()
    assert not any((p/".git").exists()for p in (d,*d.parents))
    return d


def source_data(home,i,a):
    lab,prior,known=source(home,i,a)
    assert pin(deck(i))==mark.PINS[i-1]
    files={x:sha(Path(__file__).with_name(x+".py")) for x in
           ("forego_run","forego_cases","forego_counts","storyfork_run")}
    return lab,dict(prior,code=pin((prior["code"],files)),deck=pin(deck(i)),limit=BRIEF),known


def listen(policy,sentences,state):
    # Watch the end of the current inputs, then let the normal writer finish
    # its entire answer. No observation made here goes back into the policy.
    snapshots=[]
    def capture(net,args,out):
        if not snapshots:
            assert len(args)==6 and args[5]is True and (args[2]==2).all()
            snapshots.append((tuple(u.clone()for u in args[:5]),tuple(z.clone() for z in out)))
    monitor=policy.net.relay.register_forward_hook(capture)
    try:
        trace,_=policy.say(sentences,state,limit=BRIEF)
    finally:
        monitor.remove()
    assert len(snapshots)==1
    return trace,snapshots[0]


def evaluate(policy,data):
    # Only diagnostic calls to the readout. No answer is sampled.
    relay=policy.net.relay
    allow=policy.allowed
    for x,y in data:
        actual=relay(*x,True)
        assert all(torch.equal(a,b) for a,b in zip(actual,y,strict=True))
    left,right=[r[0]for r in data]
    assert torch.equal(left[2],right[2])
    results=[]
    for m in range(8):
        args=tuple(right[j]if m&bit else left[j]for j,bit in enumerate((1,1,0,2,4)))
        scores,route=relay(*args,True)
        assert torch.isfinite(scores).all()and torch.isfinite(route).all()
        if m in (0,7):
            a,b=data[int(m==7)][1]
            assert torch.equal(scores,a)and torch.equal(route,b)
        legal=scores.masked_fill(~allow,-torch.inf)
        def gap(v):
            rivals=torch.cat((v[:,:3],v[:,4:]),1)
            return v[:,3]-rivals.max(1).values
        results.append((scores.argmax(1),legal.argmax(1),route.argmax(1),gap(scores),gap(legal)))
    t=torch.stack([torch.stack([v.double()for v in r],-1)for r in results],1).tolist()
    return [[[int(j),int(k),int(h),s,u]for j,k,h,s,u in trial]for trial in t]


@torch.no_grad()
def run(home,out,i,a,phase):
    assert phase in ("exam","repeat")
    back=phase=="repeat"
    t=time.monotonic()
    d=directory(home,i,a)
    d.mkdir(parents=True,exist_ok=True)
    def guard():
        assert time.monotonic()-t<3600 and torch.cuda.max_memory_allocated()<6.5*2**30
        assert sum(p.stat().st_size for p in d.rglob("*")if p.is_file())<96*2**20
        return old.status(home,t)
    temps=[guard()]
    lab,tag,before=source_data(home,i,a)
    file=d/(phase+".json")
    if file.exists():
        assert read(file)["proof"]["tag"]==tag
        return
    model,lex,s,_=lab.ready(home,out,i,a)
    assert fingerprint(model.state_dict())==tag["weights"]
    policy=Talk(model,lex,s,patch.PORT)
    rec={}
    blocks=deck(i)
    for b in old.order(range(0,N,12),back):
        temps.append(guard())
        block=blocks[b:b+12]
        start,state=policy.say([q[0]for q in block])
        assert [start]==before[str(b)]["before"]
        if b==0:state,key=restore_or_record(d,state,back)
        original=fingerprint(state)
        assert original==before[str(b)]["state"]
        aside,later=policy.say([q[1]for q in block],state,limit=BRIEF)
        nxt=fingerprint(later)
        table={}
        for stage in old.order(STAGES,back):
            live=state if stage=="first"else later
            trials={}
            for panel in old.order(PANELS,back):
                twin={}
                for n in old.order(range(2),back):
                    twin[n]=listen(policy,[q[4][panel][n]for q in block],live)
                hybrids=evaluate(policy,[twin[n][1]for n in (0,1)])
                trials[panel]=dict(yes=twin[0][0],no=twin[1][0],parts=hybrids)
            table[stage]=trials
        assert fingerprint(state)==original and fingerprint(later)==nxt
        rec[str(b)]=dict(opening=start,aside=aside,account=original,nxt=nxt,table=table)
        print("FOREGO",i,a,phase,b,policy.clock.ticks,round(time.monotonic()-t,2),flush=True)
    assert fingerprint(model.state_dict())==tag["weights"]
    proof=dict(tag=tag,table=rec,seen=key,ticks=policy.clock.ticks)
    if back:assert proof==read(d/"exam.json")["proof"]
    temps.append(guard())
    save(file,dict(proof=proof,stamp=wire.stamp(proof),seconds=time.monotonic()-t,
                   peak=torch.cuda.max_memory_allocated(),temp=max(temps)))


def collect(home,i,a,public):
    _,tag,before=source_data(home,i,a)
    d=directory(home,i,a)
    x,y=[read(d/(mode+".json"))for mode in ("exam","repeat")]
    proof=x["proof"]
    assert proof==y["proof"]and proof["tag"]==tag and x["stamp"]==y["stamp"]==wire.stamp(proof)
    assert read(d/"awaiting.json")==dict(file=sha(d/"awaiting.pt"),hash=proof["seen"])
    lex=ctl.Lexicon(home,i)
    cases=deck(i)
    for b in range(0,N,12):
        z=proof["table"][str(b)]
        assert [z["opening"]]==before[str(b)]["before"]and z["account"]==before[str(b)]["state"]
        for stage in STAGES:
            for panel in PANELS:
                p=z["table"][stage][panel]
                for n in range(12):
                    j=b+n
                    short=lambda data:answer(data,n,lex,BRIEF)
                    observed=[answer(z["opening"],n,lex,LIMIT),short(z["aside"])if stage=="return"else None,
                              short(p["yes"]),short(p["no"])]
                    row=mark.record(i,a,stage,panel,j,cases[j],observed,p["parts"][n])
                    public["pairs"].append(row)
    public["runs"].append(dict(**tag,exam=x["stamp"],replay=sha(d/"repeat.json"),ticks=proof["ticks"],
                restore=proof["seen"],exam_s=round(x["seconds"],2),repeat_s=round(y["seconds"],2),
                peak=max(x["peak"],y["peak"]),warm=max(x["temp"],y["temp"])))


def report(home):
    table=defaultdict(list)
    for i in (1,2,3):
        for a in ARMS:
            if (directory(home,i,a)/"repeat.json").is_file():collect(home,i,a,table)
    table.update(mark.grade(table))
    export(table,"forego")
    print("FOREGO",len(table["runs"]),"replayed","forks",len(table["pairs"]))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    home,out=map(Path,sys.argv[1:3])
    phase=sys.argv[3]
    if phase=="grade":report(home)
    else:
        for tag in sys.argv[4:]:
            i,a=tag.split("/")
            run(home,out,int(i),a,phase)
