"""PLAYHOUSE. Reuse the exact KEYSTONE free author exam. All 52M states continuous."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import keystone_read as older
import playhouse_train as fit
import quarry_say as voice
from playhouse_cases import ARMS,DEPTH,pin
from keystone_read import LIMIT,torch,w,tr,read,sha,save,rows,record,PURPOSE,goal
from playhouse_train import fingerprint


def scripts():
    return {**older.scripts(),**fit.code(),"playhouse_read":sha(Path(__file__))}


def path(home,i,a):
    return fit.place(home,i,a)/"writer"


def act(home,out,i,a):
    net,lex,s,base=fit.ready(home,out,i,a)
    n=sum(p.numel()for p in net.parameters())
    assert n==52631190 and not any(p.requires_grad for p in net.parameters())
    state=fingerprint(net.state_dict())
    cfg=base["cfg"]
    assert state!=cfg["original"]
    t=voice.Talk(net,lex,s,fit.PORT,DEPTH[a])
    return t,dict(n=n,model=state,base=cfg["original"],read=cfg["read"],carry=cfg["carry"],
                  config=pin(cfg),learned=base["model"],last=base["last"],fit=base["fit"])


@torch.no_grad()
def run(home,out,i,a,phase):
    assert phase in ("exam","repeat")
    folder=path(home,i,a)
    folder.mkdir(exist_ok=True)
    f=folder/(phase+".json")
    if f.is_file():
        r=read(f)
        assert pin(r["proof"])==r["stamp"]and r["proof"]["scripts"]==scripts()
        if phase=="repeat":assert r["proof"]==read(folder/"exam.json")["proof"]
        return
    start=time.monotonic()
    temps=[]
    def watch():
        temps.append(fit.guard(home,start))
        assert torch.cuda.max_memory_allocated()<6.5*2**30
    watch()
    t,model=act(home,out,i,a)
    ticks=t.clock.ticks
    logs,hints=record(t,i,phase=="repeat",watch)
    assert fingerprint(t.net.state_dict())==model["model"]
    proof=dict(seed=i,arm=a,model=model,records=logs,goals=hints,limit=LIMIT,deck=tr.PIN,
               purpose=pin(goal(i)),scripts=scripts(),start=ticks,steps=t.clock.ticks-ticks,
               engine=str(torch.__version__))
    if phase=="repeat":assert proof==read(folder/"exam.json")["proof"]
    watch()
    save(f,dict(proof=proof,stamp=pin(proof),seconds=time.monotonic()-start,
                peak=torch.cuda.max_memory_allocated(),temp=max(temps)))
    print("PLAYHOUSE",i,a,phase,proof["steps"],pin(proof)[:12],round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for bit in sys.argv[4:]:
        i,a=bit.split("/")
        run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),a,sys.argv[3])
