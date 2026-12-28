"""HANGTAGLIVE. Carry the learned relative weights into the ordinary author."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import downbeat_run as pulse
import hangtagr_run as reader
from downbeat_run import (original,torch,fit,prompts,control,deck,pin,validate,DECK,LIMIT,read,sha,save,
                  fingerprint,rows,parity,challenge,parent,train,Writer,Talk,confirm)

ALL=("edges","relative","symmetric")
RESULT="v2hangtaglive28"


def code():
    return dict(previous=pin(pulse.code()),position=pin(reader.code()),writer=sha(Path(__file__)))


def install(h,i,net,a):
    assert a in ALL
    kind=a if a!="symmetric"else "relative"
    r,=[x for x in rows("runs","hangtagr")if x["arm"]==kind and x["seed"]==i]
    d=reader.place(h,i,kind)
    block=read(d/"repeat.json")
    assert sha(d/"repeat.json")==r["repeat"]and r["exam"]==block["stamp"]==pin(block["proof"])
    assert block["proof"]["cfg"]["code"]==reader.code()
    start=net.switchplate
    assert fingerprint(start.state_dict())==r["origin"]
    net["switchplate"]=reader.patch(h,i,kind,start).to(next(start.parameters()).device)
    assert fingerprint(net.switchplate.state_dict())==r["model"]
    return r["model"]


def reference(h,i,a):
    assert a in ALL
    return confirm(h,i,"symmetric")


def prepare(h,out,i,a,ref,reverse,watch):
    t,meta=parent.author(h,out,i,"need")
    assert meta["model"]==ref["model"]["original"]and meta["n"]==52730115
    vote,f=train.load(h,i,"guide","cuda")
    assert f["cfg"]["source"]["threader"]==fingerprint(t.net.threader.state_dict())
    t.net["threader"]=train.Receiver(t.net.threader,vote)
    assert ref["model"]["model"]==fingerprint(t.net.state_dict())
    parity(Talk(t,"none"),ref)
    before=ref["scope"][1]
    watch()
    trained=install(h,i,t.net,a)
    t=Talk(t,"symmetric"if a=="symmetric"else "none")
    n=sum(p.numel()for p in t.net.parameters())
    assert n==ref["model"]["n"]and not any(p.requires_grad for p in t.net.parameters())
    after=challenge(t,reverse,watch)
    return t,dict(n=n,model=fingerprint(t.net.state_dict()),control=pin(ref),reader=trained),(before,after)


def place(h,i,a):
    assert h==h.resolve()and h.is_dir()and i in (1,2,3)and a in ALL
    p=h/RESULT/(a+str(i))
    assert p.resolve()==p and not any((q/".git").exists()for q in p.parents)
    return p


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
        assert sum(p.stat().st_size for p in target.parent.rglob("*")if p.is_file())<3*2**30
        temps.append(fit.guard(home,begin))
    watch()
    ref=reference(home,i,a)
    before=pin(ref)
    t,weights,extra=prepare(home,out,i,a,ref,phase=="repeat",watch)
    assert weights["control"]==before
    tick=t.clock.ticks
    reverse=phase=="repeat"
    earlier=prompts.record(t,reverse,watch)
    data=control.simulate(t,reverse,watch)
    assert fingerprint(t.net.state_dict())==weights["model"]
    proof=dict(seed=i,arm=a,model=weights,earlier=earlier,data=data,deck=DECK,limit=LIMIT,
               scope=list(extra),steps=t.clock.ticks-tick,code=code(),engine=str(torch.__version__))
    if reverse:assert proof==read(target/"exam.json")["proof"]
    watch()
    stamp=pin(proof)
    save(loc,dict(proof=proof,stamp=stamp,seconds=time.monotonic()-begin,
                  peak=torch.cuda.max_memory_allocated(),temp=max(temps)))
    print("HANGTAGLIVE",i,a,phase,proof["steps"],stamp[:12],round(time.monotonic()-begin,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for i in sys.argv[4:]:
        for a in (ALL[::-1]if sys.argv[3]=="repeat"else ALL):
            run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),a,sys.argv[3])
