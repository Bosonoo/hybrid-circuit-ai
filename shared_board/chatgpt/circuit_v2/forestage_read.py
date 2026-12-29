"""FORESTAGE. Keep the original full-author test intact and run the additional purpose forks."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import forestage_train as fit
import longkeel_read as reference
from forestage_trials import tests,PANELS
import sparekey_live as parent
from sparekey_live import (RULE,reader,train,Talk,torch,prompts,control,deck,pin,validate,DECK,LIMIT,
                          read,sha,save,fingerprint,rows,challenge)
from workorder_read import lab,voice,cell
from forestage_train import ARMS
from midscene_tests import plan
import playroom_read as previous
import playroom_trials as scene
import seedbed_cases as fresh
from midscene_read import ordinary

ALL=ARMS
QUEST="02a8c2a792674da9fa2c5a97a7c206e8455d048837ab1e1ebba43c203aeb46e7"
from cartpath_run import confirm as source
import cartpath_run as base

RESULT="v2forestageread29"


def code():
    return dict(training=pin(fit.code()),same=pin(reference.code()),control=pin(parent.code()),base=pin(base.code()),earlier=pin(previous.code()),
                questions=sha(Path(scene.__file__)),original=sha(Path(fresh.__file__)),run=sha(Path(__file__)))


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
    assert a in ARMS
    t,meta=author(h,out,i,a)
    suite,mode=("longkeel","twelve")if a=="compact"else("forestage","broad")
    fitted,=[p for p in rows("fits",suite)if p["seed"]==i and p["arm"]==mode]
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


def historical(h,i):
    d=reference.place(h,i,"twelve")
    x,y=[read(d/(k+".json"))for k in ("exam","repeat")]
    r,=[g for g in rows("runs","longkeel")if g["seed"]==i and g["arm"]=="twelve"]
    assert x["proof"]==y["proof"]and x["stamp"]==y["stamp"]==pin(x["proof"])==r["exam"]
    assert sha(d/"repeat.json")==r["repeat"]and x["proof"]["code"]==reference.code()
    return x["proof"]


def prior_match(h,i,z):
    v=historical(h,i)
    for k in ("seed","earlier","data","model","deck","limit","physical","tests","trials","challenge","scope","engine"):
        assert z[k]==v[k],k
    assert z["original_steps"]==v["steps"]


def additional(t,reverse,watch):
    order=lambda xs:list(xs)[::(-1 if reverse else 1)]
    result={}
    for k in order(range(2)):
        def selected(panel):return tests(panel)[k*12:k*12+12]
        lines=[v["start"]for v in selected("direct")]
        assert len(set(lines))==3
        entry,voltage=t.say(lines,limit=LIMIT)
        for v in (entry["tape"]["ids"],entry["attempt"],entry["lexical"]):
            assert all(a==v[j-j%4]for j,a in enumerate(v))
        shared=tuple(v[::4].repeat_interleave(4,0)for v in voltage)
        delta=max(float((a-b).abs().max())for a,b in zip(shared,voltage,strict=True))
        assert delta<1.e-4
        anchor=fingerprint(shared)
        answers={}
        for p in order(PANELS):
            subset=selected(p)
            ask=[v["ask"]for v in subset]
            y,after=t.say(ask,shared,limit=LIMIT)
            end=fingerprint(after)
            z,tail=t.say([v["later"]for v in subset],after,limit=LIMIT)
            assert fingerprint(after)==end and fingerprint(shared)==anchor
            answers[p]=dict(cue=pin(ask),response=y,end=end,later=z,final=fingerprint(tail))
            watch()
        result[str(k)]=dict(account=pin(lines),entry=entry,drift=delta,anchor=anchor,answers=answers)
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
        assert sum(p.stat().st_size for p in target.parent.rglob("*")if p.is_file())<2**31
        temps.append(fit.guard(home,begin))
    watch()
    ref=confirm(home,i,a)
    before=pin(ref)
    t,weights,extra=prepare(home,out,i,a,ref,phase=="repeat",watch)
    assert weights["control"]==before
    tick=t.clock.ticks
    reverse=phase=="repeat"
    assert scene.seal()==QUEST
    earlier=prompts.record(t,reverse,watch)
    data=control.simulate(t,reverse,watch)
    assert plan(i)=="29b5477bcc45d64df1c8f84081c236ad7e9ed542f8d40a906e35eece4138b319"
    practical=ordinary(t,i,reverse,watch)
    trials=previous.requests(t,reverse,watch)
    standard=t.clock.ticks-tick
    assert fit.trial.seal()==fit.FRESH
    transfer=additional(t,reverse,watch)
    assert fingerprint(t.net.state_dict())==weights["model"]
    proof=dict(seed=i,arm=a,model=weights,earlier=earlier,data=data,deck=DECK,limit=LIMIT,
               fresh=fit.FRESH,expanded=transfer,original_steps=standard,
               physical=practical,tests=plan(i),trials=trials,challenge=QUEST,scope=list(extra),steps=t.clock.ticks-tick,code=code(),engine=str(torch.__version__))
    if a=="compact":prior_match(home,i,proof)
    if reverse:assert proof==read(target/"exam.json")["proof"]
    watch()
    stamp=pin(proof)
    save(loc,dict(proof=proof,stamp=stamp,seconds=time.monotonic()-begin,
                  peak=torch.cuda.max_memory_allocated(),temp=max(temps)))
    print("FORESTAGE",i,a,phase,proof["steps"],stamp[:12],round(time.monotonic()-begin,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for i in sys.argv[4:]:
        for a in (ARMS[::-1]if sys.argv[3]=="repeat"else ARMS):
            run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),a,sys.argv[3])
