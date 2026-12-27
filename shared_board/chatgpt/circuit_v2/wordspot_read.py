"""WORDSPOT. Same held histories. Free production and identical controls across two exams."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wordspot_say as voice
import wordspot_probe as probe
import wordspot_counts as gate
from wordspot_cell import VIEWS
from promptbook_run import torch,fingerprint,pin,sha,fit,read,save,rows,LIMIT
from keystone_read import w,tr,record,PURPOSE,goal
import promptbook_run as prompts


def scripts():
    return {**probe.files(),**{k:sha(Path(__file__).with_name(k+".py"))for k in
                                  ("wordspot_say","wordspot_counts","wordspot_read")}}


def path(home,i,a):
    assert a in VIEWS
    return probe.path(home,i)/a


def act(home,out,i,a):
    t,model,ref=prompts.anchor(home,out,i)
    check,=[v for v in rows("runs","wordspot")if v["seed"]==i]
    assert model["model"]==check["model"]and check["repeat"]==sha(probe.path(home,i)/"repeat.json")
    # Reuse the native tick, initial activity and weights unchanged.
    author=object.__new__(voice.Talk)
    author.__dict__.update(vars(t))
    author.view=a
    assert author.net is t.net and author.clock is t.clock
    return author,model


def original(home,i,logs,hints,extra):
    p=read(prompts.source.path(home,i,prompts.ARM)/"repeat.json")["proof"]
    q=probe.receipt(home,i)
    assert logs==p["records"]and hints==p["goals"]
    assert extra==q["events"]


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
        assert sum(f.stat().st_size for f in folder.parent.parent.rglob("*")if f.is_file())<2**30
        assert time.monotonic()-start<3600
        assert torch.cuda.max_memory_allocated()<6.5*2**30
    watch()
    t,model=act(home,out,i,a)
    ticks=t.clock.ticks
    logs,hints=record(t,i,phase=="repeat",watch)
    extra=prompts.record(t,phase=="repeat",watch)
    if a=="ordinary":original(home,i,logs,hints,extra)
    assert fingerprint(t.net.state_dict())==model["model"]
    proof=dict(seed=i,arm=a,model=model,records=logs,goals=hints,limit=LIMIT,deck=tr.PIN,
               events=extra,prompts=prompts.PIN,purpose=pin(goal(i)),scripts=scripts(),start=ticks,steps=t.clock.ticks-ticks,
               engine=str(torch.__version__))
    if phase=="repeat":assert proof==read(folder/"exam.json")["proof"]
    watch()
    save(f,dict(proof=proof,stamp=pin(proof),seconds=time.monotonic()-start,
                peak=torch.cuda.max_memory_allocated(),temp=max(temps)))
    print("WORDSPOT",i,a,phase,proof["steps"],pin(proof)[:12],round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    assert gate.verify()
    for bit in sys.argv[4:]:
        for a in VIEWS:run(Path(sys.argv[1]),Path(sys.argv[2]),int(bit),a,sys.argv[3])
