"""BACKLOT. Fresh, repeated and old questions on the two 2,560-update authors."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import forestage_read as original
import repertory_final as reference
import backlot_train as fit
from forestage_read import (torch,read,sha,save,pin,fingerprint,validate,DECK,LIMIT,
    QUEST,scene,plan,prompts,control,ordinary,previous,additional,rows)
from backlot_train import ARMS
ALL=ARMS
RESULT="v2backlotread29"


def code():return dict(training=pin(fit.code()),prior=pin(original.code()),full=pin(reference.code()),
                        read=sha(Path(__file__)))


def confirm(h,i,a):return original.confirm(h,i,a)


def prepare(h,out,i,a,ref,reverse,watch):
    assert a in ARMS
    old=fit.compact.snapshot(h,i,"full",4)
    varied=fit.snapshot(h,i,4)
    fit.exposure(i,old,varied)
    if a=="compact":
        net,_,_,lex,s,_,rec=fit.compact.prepare(h,out,i,"full",4,False)
        assert rec==old
    else:
        net,_,_,lex,s,_,rec=fit.prepare(h,out,i,4,False)
        assert rec==varied
    t,meta=reference.compact.author(net,lex,s,rec)
    return reference.compact.contacts(t,meta,h,i,"full",ref,reverse,watch)


def place(h,i,a):
    assert h==h.resolve()and h.is_dir()and i in (1,2,3)and a in ALL
    p=h/RESULT/(a+str(i))
    assert p.resolve()==p and not any((q/".git").exists()for q in p.parents)
    return p


def prior_match(h,i,z):
    d=reference.place(h,i,"full")
    x,y=[read(d/(k+".json"))for k in ("exam","repeat")]
    r,=[v for v in rows("runs","repertoryfinal")if v["seed"]==i and v["arm"]=="full"]
    assert x["proof"]==y["proof"]and x["stamp"]==y["stamp"]==pin(x["proof"])==r["exam"]
    assert sha(d/"repeat.json")==r["repeat"]and x["proof"]["code"]==reference.code()
    v=x["proof"]
    for k in ("seed","earlier","data","model","deck","limit","physical","tests","trials","challenge","scope","engine"):
        assert z[k]==v[k],k
    assert z["original_steps"]==v["steps"]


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
    assert fit.first.trial.seal()==fit.first.FRESH
    transfer=additional(t,reverse,watch)
    assert fingerprint(t.net.state_dict())==weights["model"]
    proof=dict(seed=i,arm=a,model=weights,earlier=earlier,data=data,deck=DECK,limit=LIMIT,
               fresh=fit.first.FRESH,expanded=transfer,original_steps=standard,
               physical=practical,tests=plan(i),trials=trials,challenge=QUEST,scope=list(extra),steps=t.clock.ticks-tick,code=code(),engine=str(torch.__version__))
    if a=="compact":prior_match(home,i,proof)
    if reverse:assert proof==read(target/"exam.json")["proof"]
    watch()
    stamp=pin(proof)
    save(loc,dict(proof=proof,stamp=stamp,seconds=time.monotonic()-begin,
                  peak=torch.cuda.max_memory_allocated(),temp=max(temps)))
    print("BACKLOT",i,a,phase,proof["steps"],stamp[:12],round(time.monotonic()-begin,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for i in sys.argv[4:]:
        for a in (ARMS[::-1]if sys.argv[3]=="repeat"else ARMS):
            run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),a,sys.argv[3])
