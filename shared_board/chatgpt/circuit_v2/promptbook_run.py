"""PROMPTBOOK. Same writer and state with nine mutually exclusive continuations."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import keystone_read as source
from keystone_read import torch,fingerprint,pin,sha,fit,read,save,old,rows,LIMIT
from promptbook_cases import deck,BRANCH
PIN="44fe56de8558e1de3a1c7d5bebcdd5f06117c08034a4bfa938270657cc49b9c0"
ARM="before"
ROOT="v2promptbook28"


def files():
    return {**source.scripts(),**{t:sha(Path(__file__).with_name(t+".py"))for t in
                                   ("promptbook_cases","promptbook_run")}}


def folder(home,i):
    p=home/ROOT/str(i)
    assert home.is_dir()and p.resolve()==p and not any((q/".git").exists()for q in (p,*p.parents))
    assert i in (1,2,3)
    return p


def anchor(home,out,i):
    t,model=source.act(home,out,i,ARM)
    ref,=[r for r in rows("writers","keystone")if r["arm"]==ARM and r["seed"]==i]
    x=source.path(home,i,ARM)
    assert ref["repeat"]==sha(x/"repeat.json")
    z=read(x/"repeat.json")["proof"]
    assert z==read(x/"exam.json")["proof"]and pin(z)==ref["exam"]
    assert model==z["model"]and model["model"]==ref["model"]and z["scripts"]==source.scripts()
    return t,model,ref["exam"]


def record(t,rev,guard):
    assert pin(deck())==PIN
    detail={}
    def say(x,s=None):return t.say(x,s,limit=LIMIT,variant="both")
    for k in old.order([0,12],rev):
        block=deck()[k:k+12]
        guard()
        enter,state=say([r[0]for r in block])
        before=fingerprint(state)
        tasks={}
        for which in old.order(BRANCH,rev):
            h=BRANCH.index(which)
            guard()
            spoken,during=say([r[2][h][0]for r in block],state)
            saved=fingerprint(during)
            answer,at=say([r[3]for r in block],during)
            assert fingerprint(during)==saved and fingerprint(state)==before
            tasks[which]=dict(output=spoken,next=answer,saved=saved,final=fingerprint(at))
            if h==0:
                other,matched=say([r[2][h][0]for r in block],tuple(v.clone()for v in state))
                assert other==spoken and fingerprint(matched)==saved
        detail[str(k)]=dict(received=enter,anchor=before,tasks=tasks)
    return detail


@torch.no_grad()
def run(home,out,i,mode):
    assert mode in ("exam","repeat")
    d=folder(home,i)
    d.mkdir(parents=True,exist_ok=True)
    loc=d/(mode+".json")
    if loc.exists():
        got=read(loc)
        assert got["stamp"]==pin(got["proof"])and got["proof"]["files"]==files()
        if mode=="repeat":assert got["proof"]==read(d/"exam.json")["proof"]
        return
    start=time.monotonic()
    temps=[]
    def guard():
        temps.append(fit.guard(home,start))
        assert torch.cuda.max_memory_allocated()<6.5*2**30 and time.monotonic()-start<3600
    guard()
    t,model,ref=anchor(home,out,i)
    clock=t.clock.ticks
    log=record(t,mode=="repeat",guard)
    assert fingerprint(t.net.state_dict())==model["model"]
    proof=dict(files=files(),seed=i,model=model,base=ref,deck=PIN,limit=LIMIT,events=log,
               start=clock,steps=t.clock.ticks-clock,engine=str(torch.__version__))
    if mode=="repeat":assert proof==read(d/"exam.json")["proof"]
    guard()
    save(loc,dict(proof=proof,stamp=pin(proof),seconds=time.monotonic()-start,temp=max(temps),
                  peak=torch.cuda.max_memory_allocated()))
    print("PROMPTBOOK",i,mode,proof["steps"],pin(proof)[:12],round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for i in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),sys.argv[3])
