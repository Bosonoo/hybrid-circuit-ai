"""REPERTORY. Distinguish tutoring from actual free acquisition and transfer."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import repertory_train as fit
import longkeel_read as parent
from longkeel_read import (voice,lab,cell,train,reader,RULE,Talk,pin,read,sha,torch,save,
                           rows,fingerprint,LIMIT,challenge,scene,fresh,source)
from repertory_train import ARMS,MAP,sites
from matinee_cases import deck
from understudy_run import reference
from understudy_prefix import prefix,choices
from playroom_teach import u,answer,recent,parallel,apply_current,packet
import playroom_teach as teacher


PUBLIC=("direct","reword","other","cancel")
ROOT="v2repertoryview28"


def code():
    return dict(training=pin(fit.code()),parent=pin(parent.code()),practice=sha(Path(teacher.__file__)),
                curve=sha(Path(__file__)))


def place(h,i,a,b):
    fit.place(h,i,a,b)
    d=h/ROOT/(a+str(i))/str(b)
    assert d.resolve()==d
    return d


def guard(h,t):
    assert sum(p.stat().st_size for p in (h/ROOT).rglob("*")if p.is_file())<2**31
    return fit.guard(h,t)


def author(net,lex,s,record):
    base=dict(cfg=record["cfg"],model=record["mark"]["model"],last=record["mark"]["file"])
    assert net.inlet.workorder=="need" and base["cfg"]["reader"]==fingerprint(net.switchplate.state_dict())
    net.writer.goal.method="both"
    supply=base["cfg"]["selector"]
    n=sum(p.numel()for p in net.parameters())
    state=fingerprint(net.state_dict())
    assert n==52730115 and not any(p.requires_grad for p in net.parameters())
    assert net.returning.weight.abs().max()>0.
    with lab.routed(net,"slow"):
        t=voice.Talk(net,lex,s,fit.PORT,12)
        value=t.clock
        test=[tuple(x.clone() for x in g)for g in value.init]
        test[-2][0].fill_(.5)
        test[-2][3].fill_(1.)
        test[-2][4].fill_(.5)
        test=tuple(test)
        value.buf.copy_(voice.pack(test))
        value.x.fill_(2)
        expected=voice.voltage(net.writer,value.x,value.current,12,test)
        actual=value.one()
        assert torch.equal(actual,torch.cat((expected[0][:,0],voice.pack(expected[1])),1))
        assert torch.equal(value.v,expected[2][:,0])
    absent=voice.voltage(net.writer,value.x,value.current,12,test)
    assert not torch.equal(absent[2],expected[2])
    value.buf.copy_(voice.pack(value.init))
    value.x.fill_(1)
    return cell.Talk(t,"both"),dict(n=n,reader=base["cfg"]["reader"],model=state,trained=base["model"],single=base["last"],parent=base["cfg"]["origin"],**supply)


def contacts(t,meta,h,i,a,ref,reverse,watch,complete=True):
    assert a in ARMS
    assert meta["n"]==52730115
    vote,f=train.load(h,i,"guide","cuda")
    assert f["cfg"]["source"]["threader"]==fingerprint(t.net.threader.state_dict())
    t.net["threader"]=train.Receiver(t.net.threader,vote)
    before=ref["scope"][1]
    watch()
    gate,trace=reader.learn.load(h,i,RULE,"cuda")
    rec,=[v for v in rows("runs","sparekeyr")if v["seed"]==i and v["arm"]==RULE]
    assert rec["start"]==fingerprint(t.net.switchplate.state_dict())
    assert rec["file"]==trace["mark"]["file"]and rec["model"]==fingerprint(gate.state_dict())
    assert sha(reader.place(h,i,RULE)/"repeat.json")==rec["repeat"]
    t.net["switchplate"]=gate
    t=Talk(t,"both")
    n=sum(p.numel()for p in t.net.parameters())
    assert n==ref["model"]["n"]and not any(p.requires_grad for p in t.net.parameters())
    after=challenge(t,reverse,watch)if complete else "omitted"
    return t,dict(n=n,original=ref["model"]["model"],model=fingerprint(t.net.state_dict()),
                   trained=meta["trained"],snapshot=meta["single"],reader=rec["model"],control=pin(ref)),(before,after)


def episodes(t,i,rev,watch):
    def order(v):return list(v)[::(-1 if rev else 1)]
    sessions={}
    for start in order(range(0,48,12)):
        batch=deck(i)[start:start+12]
        opening,state=t.say([b["entry"]for b in batch],limit=LIMIT)
        for k in (opening["tape"]["ids"],opening["attempt"],opening["lexical"]):
            assert all(v==k[j^1]for j,v in enumerate(k))
        anchor=tuple(x[::2].repeat_interleave(2,0)for x in state)
        assert max(float((a-b).abs().max())for a,b in zip(state,anchor,strict=True))<1.e-4
        tag=fingerprint(anchor)
        trials={}
        for k in order(("exact","cancel")):
            lines=[q["lines"][k]for q in batch]
            response,next1=t.say(lines,anchor,limit=LIMIT)
            mid=fingerprint(next1)
            second,final=t.say([v["later"]for v in batch],next1,limit=LIMIT)
            assert mid==fingerprint(next1)and tag==fingerprint(anchor)
            trials[k]=dict(ask=pin(lines),response=response,after=mid,later=second,end=fingerprint(final))
            watch()
        sessions[start]=dict(deck=pin(batch),intro=opening,before=tag,
                             arms={k:trials[k]for k in ("exact","cancel")})
    return [sessions[j]for j in range(0,48,12)]


def requests(t,reverse,watch):
    def order(seq):return list(seq)[::(-1 if reverse else 1)]
    series={}
    for family,k in order((("main",0),("main",1))):
        earlier=family=="old"
        def deck(p):
            return fresh.cases(p)if earlier else scene.play(p)[k*12:k*12+12]
        subjects=deck("open"if earlier else"direct")
        texts=[u["base"if earlier else"start"]for u in subjects]
        assert all(t==texts[j-j%4]for j,t in enumerate(texts))
        entry,state=t.say(texts,limit=LIMIT)
        for tag in (entry["tape"]["ids"],entry["attempt"],entry["lexical"]):
            assert all(v==tag[j-j%4]for j,v in enumerate(tag))
        # A single account has one actual origin. Retain the numerical tolerance
        # already checked in SEEDBED even for the non-selected duplicate lanes.
        origin=tuple(x[::4].repeat_interleave(4,0)for x in state)
        drift=max(float((x-y).abs().max())for x,y in zip(state,origin,strict=True))
        assert drift<1.e-4
        anchor=fingerprint(origin)
        result={}
        for p in order(PUBLIC):
            group=deck(p)
            lines=[u["cue"if earlier else"ask"]for u in group]
            y,after=t.say(lines,origin,limit=LIMIT)
            end=fingerprint(after)
            z=last=None
            if not earlier:
                z,post=t.say([u["later"]for u in group],after,limit=LIMIT)
                last=fingerprint(post)
            assert anchor==fingerprint(origin)and end==fingerprint(after)
            result[p]=dict(cue=pin(lines),response=y,end=end,later=z,final=last)
            watch()
        series[family+str(k)]=dict(account=pin(texts),entry=entry,original=fingerprint(state),
                                    drift=drift,anchor=anchor,answers=result)
    return series


@torch.no_grad()

def earlier(h,i,a):
    source0,arm=MAP[a]
    old=reference(h,source0,i,arm)
    assert arm in ("aligned","twelve")
    control=parent.previous if source0=="playroom"else parent
    path=control.place(h,i,arm)
    original=read(path/"exam.json")
    assert original["stamp"]==pin(original["proof"])==old["parent"]
    p=original["proof"]
    assert p["model"]==old["model"]
    practice=[dict(trial,arms={k:trial["arms"][k]for k in ("exact","cancel")})for trial in old["trials"]]
    free={}
    for k in ("main0","main1"):
        v=p["trials"][k]
        free[k]=dict(v,answers={key:v["answers"][key]for key in PUBLIC})
    return practice,free,p["model"]


def guide(net,lex,s,i,j,check):
    x,(row,at,request,y,_),info,marker,_=packet(i,j,lex,s,"cuda","aligned")
    assert marker==check["samples"]and check["ordinary"]>0
    sig,m,prior,electrical,enabled,begin=apply_current(net,x,info)
    assert enabled.sum()==len(y)and enabled[row,at].all()and torch.equal(begin[row,at]-1,request)
    with torch.autocast("cuda",dtype=torch.bfloat16):
        original,_,v=u.voltage(net.writer,x,electrical)
    valid=((row==2)|(row==3))&(request==1)
    labels=y[valid]
    n=labels.numel()
    r,t,w=row[valid],at[valid],request[valid]
    raw=original[r,t].float()
    signal=sig[r,w]
    features=answer(net,x[r,t],v[r,t],prior[r,w],signal,m[r,w])
    route=parallel(net.treadle,*features)
    logits=recent.project(net.relay,route,raw,signal)
    assert logits.isfinite().all()and n==check["ordinary"]
    # These sequences each start with their own response contact. Other rows
    # cannot influence a new response under the original reset of the relay.
    assert features[-1].sum()==2
    predicted=logits.argmax(1)
    mass=logits.log_softmax(1).gather(1,labels[:,None])[:,0]
    targets=[lex.pieces(branch[1])[0]for branch in sites.work(i,j)[1]]
    assert labels.tolist()==targets[0]+targets[1]
    other,first=choices(targets)
    out=[]
    left=0
    for k,(gold,rival,f)in enumerate(zip(targets,other,first,strict=True)):
        right=left+len(gold)
        guess=predicted[left:right].tolist()
        assert r[left:right].eq(k+2).all()and features[-1][left]and gold[-1]==3
        margin=logits[left+f,gold[f]]-logits[left+f,rival[f]]
        out.append(dict(j=j,k=k,n=len(guess),sample=pin(marker),teacher=pin(gold),winner=pin(guess),
              correct=sum(a==b for a,b in zip(guess,gold,strict=True)),stop=int(guess[-1]==3),
              exact=int(guess==gold),prefix=prefix(guess,gold),point=f,first=int(guess[f]==gold[f]),
              prefer=int(margin>1.e-6),margin=round(float(margin)*1.e6),
              log=round(float(mass[left:right].double().sum())*1.e6)))
        left=right
    return out


@torch.no_grad()
def run(h,out,i,a,b,phase):
    assert phase in ("exam","repeat")and scene.seal()==parent.QUEST
    reverse=phase=="repeat"
    t0=time.monotonic()
    d=place(h,i,a,b)
    d.mkdir(exist_ok=True,parents=True)
    dest=d/(phase+".json")
    if dest.exists():
        x=read(dest)
        assert x["proof"]["code"]==code()and x["stamp"]==pin(x["proof"])
        if reverse:assert x["proof"]==read(d/"exam.json")["proof"]
        return
    temps=[]
    def watch():temps.append(guard(h,t0))
    watch()
    if b==1:baseline=earlier(h,i,a)
    net,part,_,lex,s,cfg,record=fit.prepare(h,out,i,a,b,False)
    watch()
    fit.accel.enable()
    mark=fingerprint(net.state_dict())
    guided={}
    with lab.routed(net,"slow"):
        for j in sorted(sites.SPECIAL,reverse=reverse):
            guided[j]=guide(net,lex,s,i,j,record["tape"][j-1])
            if len(guided)%40==0:watch()
    fit.accel.enable(False)
    assert fingerprint(net.state_dict())==mark and len(guided)==240
    guided=[v for j in sorted(guided)for v in guided[j]]
    print("REPERTORY",i,a,b,phase,"checked",len(guided),round(time.monotonic()-t0,2),flush=True)
    t,meta=author(net,lex,s,record)
    assert meta["model"]==mark
    t,info,_=contacts(t,meta,h,i,a,source(h,i),reverse,watch,False)
    if b==1:assert info==baseline[2]
    start=t.clock.ticks
    if reverse:free=requests(t,reverse,watch)
    practice=episodes(t,i,reverse,watch)
    if not reverse:free=requests(t,reverse,watch)
    if b==1:assert practice==baseline[0]and free==baseline[1]
    assert fingerprint(net.state_dict())==info["model"]
    proof=dict(seed=i,arm=a,cycle=b,limit=LIMIT,model=info,code=code(),deck=parent.QUEST,
              guided=guided,practice=practice,free=free,ticks=t.clock.ticks-start)
    if reverse:assert proof==read(d/"exam.json")["proof"]
    watch()
    mark=pin(proof)
    save(dest,dict(proof=proof,stamp=mark,seconds=time.monotonic()-t0,
                   peak=torch.cuda.max_memory_allocated(),temp=max(temps)))
    print("REPERTORY",i,a,b,phase,proof["ticks"],mark[:12],round(time.monotonic()-t0,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for key in sys.argv[4:]:
        run(Path(sys.argv[1]),Path(sys.argv[2]),*fit.parse(key),sys.argv[3])
