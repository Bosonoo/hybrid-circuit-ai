"""PLAYROOM. Use the same balanced commands and cross-turn associations in each free author."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import playroom_train as fit
import sparekey_live as parent
from sparekey_live import (RULE,reader,train,Talk,torch,prompts,control,deck,pin,validate,DECK,LIMIT,
                          read,sha,save,fingerprint,rows,challenge)
from workorder_read import lab,voice,cell
from playroom_train import ARMS
from midscene_tests import plan
import midscene_read as previous
import playroom_trials as scene
import seedbed_cases as fresh
from midscene_read import ordinary

CONTROL="compose"
ALL=(CONTROL,*ARMS)
QUEST="02a8c2a792674da9fa2c5a97a7c206e8455d048837ab1e1ebba43c203aeb46e7"
from cartpath_run import confirm as source
import cartpath_run as base

RESULT="v2playroomread28"


def code():
    return dict(training=pin(fit.code()),control=pin(parent.code()),base=pin(base.code()),earlier=pin(previous.code()),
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
    if a==CONTROL:
        t,meta,extra=previous.prepare(h,out,i,a,ref,reverse,watch)
        folder=previous.place(h,i,a)
        r,=[q for q in rows("runs","midscene")if q["seed"]==i and q["arm"]==a]
        x,y=[read(folder/(v+".json"))for v in ("exam","repeat")]
        z=x["proof"]
        assert z==y["proof"]and x["stamp"]==y["stamp"]==pin(z)==r["exam"]
        assert r["repeat"]==sha(folder/"repeat.json")and z["code"]==previous.code()
        assert meta==z["model"]and list(extra)==z["scope"]
        return t,meta,extra
    t,meta=author(h,out,i,a)
    fitted,=[p for p in rows("fits","playroom")if p["seed"]==i and p["arm"]==a]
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


def requests(t,reverse,watch):
    def order(seq):return list(seq)[::(-1 if reverse else 1)]
    series={}
    for family,k in order((("main",0),("main",1),("old",0))):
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
        for p in order(fresh.PANELS if earlier else scene.PANELS):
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
    if a==CONTROL:
        prev=read(previous.place(home,i,a)/"exam.json")["proof"]
        assert prev["physical"]==practical and prev["data"]==data and prev["earlier"]==earlier
    trials=requests(t,reverse,watch)
    assert fingerprint(t.net.state_dict())==weights["model"]
    proof=dict(seed=i,arm=a,model=weights,earlier=earlier,data=data,deck=DECK,limit=LIMIT,
               physical=practical,tests=plan(i),trials=trials,challenge=QUEST,scope=list(extra),steps=t.clock.ticks-tick,code=code(),engine=str(torch.__version__))
    if reverse:assert proof==read(target/"exam.json")["proof"]
    watch()
    stamp=pin(proof)
    save(loc,dict(proof=proof,stamp=stamp,seconds=time.monotonic()-begin,
                  peak=torch.cuda.max_memory_allocated(),temp=max(temps)))
    print("PLAYROOM",i,a,phase,proof["steps"],stamp[:12],round(time.monotonic()-begin,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for i in sys.argv[4:]:
        for a in (ALL[::-1]if sys.argv[3]=="repeat"else ALL):
            run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),a,sys.argv[3])
