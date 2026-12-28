"""REPERTORY. Full evaluation at the registered final step and exact compact comparison."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import repertory_curve as compact
from repertory_curve import fit,ARMS,MAP,rows
from longkeel_read import (pin,scene,prompts,control,plan,DECK,LIMIT,validate,QUEST,ordinary,
                           requests,source,read,sha,save,torch,fingerprint)
from matinee_run import parent
OLD=("aligned","twelve")
ALL=(*OLD,*ARMS)
RESULT="v2repertoryview28"


def code():return dict(curve=pin(compact.code()),full=sha(Path(__file__)))


def place(h,i,a):
    if a in OLD:return parent("playroom"if a=="aligned"else"longkeel").place(h,i,a)
    d=compact.place(h,i,a,4).parent/"final"
    assert d.resolve()==d
    return d


def confirm(h,i,a):
    assert a in ALL
    return source(h,i)


def compare(h,i,a,trials,weights):
    d=compact.place(h,i,a,4)
    x,y=(read(d/(q+".json"))for q in ("exam","repeat"))
    z=x["proof"]
    r,=[v for v in rows("runs","repertory")if v["seed"]==i and v["arm"]==a and v["cycle"]==4]
    assert pin(z)==r["exam"]==x["stamp"]==y["stamp"]and y["proof"]==z
    assert r["repeat"]==sha(d/"repeat.json")and z["code"]==compact.code()
    assert weights==z["model"]
    for k,v in z["free"].items():
        u=trials[k]
        assert v==dict(u,answers={p:u["answers"][p]for p in compact.PUBLIC})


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
        temps.append(compact.guard(home,begin))
    watch()
    ref=confirm(home,i,a)
    before=pin(ref)
    net,_,_,lex,s,_,receipt=fit.prepare(home,out,i,a,4,False)
    t,meta=compact.author(net,lex,s,receipt)
    t,weights,extra=compact.contacts(t,meta,home,i,a,ref,phase=="repeat",watch)
    assert weights["control"]==before
    tick=t.clock.ticks
    reverse=phase=="repeat"
    assert scene.seal()==QUEST
    earlier=prompts.record(t,reverse,watch)
    data=control.simulate(t,reverse,watch)
    assert plan(i)=="29b5477bcc45d64df1c8f84081c236ad7e9ed542f8d40a906e35eece4138b319"
    practical=ordinary(t,i,reverse,watch)
    trials=requests(t,reverse,watch)
    compare(home,i,a,trials,weights)
    assert fingerprint(t.net.state_dict())==weights["model"]
    proof=dict(seed=i,arm=a,model=weights,earlier=earlier,data=data,deck=DECK,limit=LIMIT,
               physical=practical,tests=plan(i),trials=trials,challenge=QUEST,scope=list(extra),steps=t.clock.ticks-tick,code=code(),engine=str(torch.__version__))
    if reverse:assert proof==read(target/"exam.json")["proof"]
    watch()
    stamp=pin(proof)
    save(loc,dict(proof=proof,stamp=stamp,seconds=time.monotonic()-begin,
                  peak=torch.cuda.max_memory_allocated(),temp=max(temps)))
    print("REPERTORY full",i,a,phase,proof["steps"],stamp[:12],round(time.monotonic()-begin,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for i in sys.argv[4:]:
        for a in (ARMS[::-1]if sys.argv[3]=="repeat"else ARMS):
            run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),a,sys.argv[3])
