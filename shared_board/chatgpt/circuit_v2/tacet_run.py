"""TACET. Unaided free text and matched decisions during a three-turn interaction."""
from pathlib import Path
import sys,time
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import tacet_train as fit
import repertory_curve as curve
from tacet_train import ARMS,STAMP,rows,cards
from longkeel_read import (pin,scene,prompts,control,DECK,LIMIT,validate,QUEST,
                           source,read,sha,save,torch,fingerprint)
ROOT="v2tacetread28"


def code():return dict(curve=pin(curve.code()),fit=pin(fit.code()),run=sha(Path(__file__)))


def place(h,i,a):
    assert i in (1,2,3)and a in ARMS and h.resolve()==h and h.is_dir()
    d=h/ROOT/(a+str(i))
    assert d==d.resolve() and not any((q/".git").exists()for q in (d,*d.parents))
    return d


def compare(h,i,trials,practice,weights):
    d=curve.place(h,i,"full",2)
    x,y=[read(d/(q+".json"))for q in ("exam","repeat")]
    z=x["proof"]
    r,=[v for v in rows("runs","repertory")if (v["seed"],v["arm"],v["cycle"])==(i,"full",2)]
    assert pin(z)==r["exam"]==x["stamp"]==y["stamp"]and y["proof"]==z
    assert r["repeat"]==sha(d/"repeat.json")and z["code"]==curve.code()
    assert weights==z["model"]and practice==z["practice"]
    for k,v in z["free"].items():
        u=trials[k]
        assert v==dict(u,answers={p:u["answers"][p]for p in cards.OLD})


def run(home,out,i,a,phase):
    assert phase in ("exam","repeat")and validate()==DECK and scene.seal()==QUEST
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
    reverse=phase=="repeat"
    ref=source(home,i)
    before=pin(ref)
    net,lex,s,receipt=fit.prepare(home,out,i,a)
    assert cards.exam(lex)==STAMP
    # Same inference code, clock, model size, command contacts and lexical allowance.
    t,meta=curve.author(net,lex,s,receipt)
    t,weights,extra=curve.contacts(t,meta,home,i,"full",ref,reverse,watch)
    assert weights["control"]==before and weights["n"]==52733417
    tick=t.clock.ticks
    earlier=prompts.record(t,reverse,watch)
    data=control.simulate(t,reverse,watch)
    if reverse:practice=curve.episodes(t,i,reverse,watch)
    with patch.object(curve,"PUBLIC",cards.PANELS),patch.object(curve,"scene",cards):
        trials=curve.requests(t,reverse,watch)
    if not reverse:practice=curve.episodes(t,i,reverse,watch)
    if a=="game":compare(home,i,trials,practice,weights)
    assert fingerprint(t.net.state_dict())==weights["model"]
    proof=dict(seed=i,arm=a,model=weights,earlier=earlier,data=data,deck=DECK,limit=LIMIT,practice=practice,
               trials=trials,challenge=QUEST,expanded=STAMP,scope=list(extra),steps=t.clock.ticks-tick,
               code=code(),engine=str(torch.__version__))
    if reverse:assert proof==read(target/"exam.json")["proof"]
    watch()
    stamp=pin(proof)
    save(loc,dict(proof=proof,stamp=stamp,seconds=time.monotonic()-begin,
                  peak=torch.cuda.max_memory_allocated(),temp=max(temps)))
    print("TACET",i,a,phase,proof["steps"],stamp[:12],round(time.monotonic()-begin,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for key in sys.argv[4:]:
        run(Path(sys.argv[1]),Path(sys.argv[2]),*fit.parse(key),sys.argv[3])
