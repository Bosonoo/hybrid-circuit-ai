"""MIDSCENE. Use the same balanced commands and cross-turn associations in each free author."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import midscene_train as fit
import sparekey_live as parent
from sparekey_live import (RULE,reader,train,Talk,torch,prompts,control,deck,pin,validate,DECK,LIMIT,
                          read,sha,save,fingerprint,rows,challenge)
from workorder_read import lab,voice,cell
from midscene_train import ARMS
import midscene_tests as test
from midscene_tests import ALL,batches,plan,tests,CONTROL
from cartpath_run import confirm as source
import cartpath_run as base

RESULT="v2midsceneread28"


def code():
    return dict(training=pin(fit.code()),control=pin(parent.code()),base=pin(base.code()),questions=sha(Path(test.__file__)),run=sha(Path(__file__)))


def confirm(h,i,a):
    assert a in ALL
    return source(h,i)


def author(home,out,i,a):
    net,lex,s,base=fit.ready(home,out,i,a)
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


def prepare(h,out,i,a,ref,reverse,watch):
    if a==CONTROL:
        x=parent.confirm(h,i,"need")
        t,meta,extra=parent.prepare(h,out,i,"need",x,reverse,watch)
        assert meta==ref["model"]and pin(extra)==pin(ref["scope"])
        return t,dict(meta,control=pin(ref)),extra
    t,meta=author(h,out,i,a)
    fitted,=[p for p in rows("fits","midscene")if p["seed"]==i and p["arm"]==a]
    assert meta["trained"]==fitted["model"]and meta["single"]==fitted["final"]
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
    after=challenge(t,reverse,watch)
    return t,dict(n=n,original=ref["model"]["model"],model=fingerprint(t.net.state_dict()),
                   trained=meta["trained"],snapshot=meta["single"],reader=rec["model"],control=pin(ref)),(before,after)


def place(h,i,a):
    assert h==h.resolve()and h.is_dir()and i in (1,2,3)and a in ALL
    p=h/RESULT/(a+str(i))
    assert p.resolve()==p and not any((q/".git").exists()for q in p.parents)
    return p


def ordinary(t,i,reverse,watch):
    cases=list(batches(i))
    result=[None]*len(cases)
    for v in range(len(cases)-1,-1,-1)if reverse else range(len(cases)):
        p,seq,m,n=cases[v]
        trial=tests(i,p)
        state=None;items=[]
        for k in range(n):
            lines=[trial[j]["turns"][k][1]for j in seq]
            record,state=t.say(lines,state,limit=LIMIT)
            assert all(z.isfinite().all()for z in state)
            items.append(dict(cue=pin(lines),answer=record,state=fingerprint(state)))
        result[v]=dict(panel=p,ids=seq,count=m,turns=items)
        watch()
    return result


@torch.no_grad()
def run(home,out,i,a,phase):
    assert phase in ("exam","repeat")and validate()==DECK
    begin=time.monotonic()
    target=place(home,i,a)
    target.mkdir(exist_ok=True,parents=True)
    loc=target/(phase+".json")
    if loc.exists():
        d=read(loc)
        assert d["stamp"]==pin(d["proof"])and d["proof"]["code"]==code()
        if phase=="repeat":assert d["proof"]==read(target/"exam.json")["proof"]
        return
    temps=[]
    def watch():
        assert sum(p.stat().st_size for p in target.parent.rglob("*")if p.is_file())<2**30
        temps.append(fit.guard(home,begin))
    watch()
    ref=confirm(home,i,a)
    before=pin(ref)
    t,weights,extra=prepare(home,out,i,a,ref,phase=="repeat",watch)
    assert weights["control"]==before
    tick=t.clock.ticks
    reverse=phase=="repeat"
    if a==CONTROL:
        earlier=data=None
    else:
        earlier=prompts.record(t,reverse,watch)
        data=control.simulate(t,reverse,watch)
    assert plan(i)=="29b5477bcc45d64df1c8f84081c236ad7e9ed542f8d40a906e35eece4138b319"
    practical=ordinary(t,i,reverse,watch)
    assert fingerprint(t.net.state_dict())==weights["model"]
    proof=dict(seed=i,arm=a,model=weights,earlier=earlier,data=data,deck=DECK,limit=LIMIT,
               physical=practical,tests=plan(i),scope=list(extra),steps=t.clock.ticks-tick,code=code(),engine=str(torch.__version__))
    if reverse:assert proof==read(target/"exam.json")["proof"]
    watch()
    stamp=pin(proof)
    save(loc,dict(proof=proof,stamp=stamp,seconds=time.monotonic()-begin,
                  peak=torch.cuda.max_memory_allocated(),temp=max(temps)))
    print("MIDSCENE",i,a,phase,proof["steps"],stamp[:12],round(time.monotonic()-begin,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for i in sys.argv[4:]:
        for a in (ALL[::-1]if sys.argv[3]=="repeat"else ALL):
            run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),a,sys.argv[3])
