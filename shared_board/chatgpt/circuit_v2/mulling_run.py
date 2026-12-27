"""MULLING. Intervene on a single frozen writer bank. No new inputs or training."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import splice_run as ref
from splice_run import torch,LIMIT,w,pin,fit,old,read,save,sha,rows,act,voice,world
from mulling_cell import Pulse,MODES


def scripts():
    return {**ref.scripts(),**{k:sha(Path(__file__).with_name(k+".py"))for k in
             ("mulling_run","mulling_cell")}}


def path(home,i):
    assert home.resolve()==home and home.is_dir()
    assert i in (1,2,3)and not any((p/".git").exists()for p in (home,*home.parents))
    d=home/"v2mulling27"/str(i)
    assert d.resolve()==d
    return d


def turn(actor,msg,state):
    ck=actor.clock
    ck.totals.zero_()
    snap=fit.fingerprint(state)
    log,end=voice.Talk.say(actor,msg,state,limit=LIMIT,variant="both")
    assert snap==fit.fingerprint(state)
    n=ck.totals.tolist()
    # The later mask needs a nonzero drive. The same final stop rule
    # is used as on the native writer. A stop never gets substeps.
    for counts,ids in zip(n,log["tape"]["ids"],strict=True):
        assert counts[0]==1 and 0<=counts[1]<=sum(k>=8 for k in ids)
    return dict(log=log,end=fit.fingerprint(end),active=n),end


def trials(actor,items,archive,start,reverse,watch):
    ck=actor.clock
    logs={}
    for batch in old.order(range(0,48,12),reverse):
        visits=items[batch:batch+12]
        native=archive[str(batch)]["both"]
        ck.tune("one")
        state=None
        for k in range(4):
            lines=[row[0][k]for row in visits]
            log,state=voice.Talk.say(actor,lines,state,limit=LIMIT,variant="both")
            assert log==native["opening"][k]
        before=fit.fingerprint(state)
        assert before==native["origin"]
        other={}
        for mode in old.order(MODES,reverse):
            ck.tune(mode)
            branches={}
            for label in old.order(w.BRANCH,reverse):
                watch()
                lines=[row[1][w.BRANCH.index(label)]for row in visits]
                msg,end=turn(actor,lines,state)
                prior=native["branches"][label]
                # At the first answer decision the complete owner and
                # learned subject evidence are identical across conditions.
                for key in ("input","bank","drive","signals","prime","subject","score","trace_word","lexical"):
                    assert msg["log"][key]==prior["log"][key]
                assert msg["log"]["tape"]["start"]==prior["log"]["tape"]["start"]
                if mode=="one":
                    assert msg["log"]==prior["log"]and msg["end"]==prior["end"]
                    if label=="story"and batch==0:
                        saved=tuple(t.clone()for t in state)
                        replay,sham=turn(actor,lines,saved)
                        assert replay==msg and all(torch.equal(t,y)for t,y in zip(sham,end,strict=True))
                if label=="story":
                    halt,_=turn(actor,[r[1][3]for r in visits],end)
                    if mode=="one":
                        assert halt["log"]==prior["refusal"]and halt["end"]==prior["ending"]
                    msg["after"]=halt
                assert fit.fingerprint(state)==before
                branches[label]=msg
            other[mode]=branches
        logs[str(batch)]=dict(start=before,items=other)
        print("MULLING",batch,round(time.monotonic()-start,2),flush=True)
    return logs


@torch.no_grad()
def run(home,out,i,phase):
    assert phase in ("exam","repeat")
    d=path(home,i)
    d.mkdir(exist_ok=True,parents=True)
    dest=d/(phase+".json")
    reverse=phase=="repeat"
    if dest.exists():
        v=read(dest)
        assert v["proof"]["scripts"]==scripts()and pin(v["proof"])==v["stamp"]
        if reverse:assert v["proof"]==read(d/"exam.json")["proof"]
        return
    start=time.monotonic()
    temps=[]
    def watch():
        temps.append(fit.old.status(home,start))
        assert time.monotonic()-start<3600
        assert sum(p.stat().st_size for p in d.parent.rglob("*")if p.is_file())<2**30
        assert torch.cuda.max_memory_allocated()<6.5*2**30
    watch()
    proof,archive=ref.replay(home,i)
    actor,model=act(home,out,i,"rc")
    assert model["model"]==proof["model"]
    clock=actor.clock
    actor.clock=Pulse(actor.net.writer)
    assert actor.clock.proof==clock.proof
    cases=world.deck()
    w.check(cases)
    initial=actor.clock.ticks
    logs=trials(actor,cases,archive,start,reverse,watch)
    assert fit.fingerprint(actor.net.state_dict())==proof["model"]
    watch()
    result=dict(seed=i,source=proof["exam"],model=proof["model"],cases=world.PIN,
        scripts=scripts(),ticks=actor.clock.ticks-initial,logs=logs,engine=str(torch.__version__))
    if reverse:assert result==read(d/"exam.json")["proof"]
    save(dest,dict(proof=result,stamp=pin(result),seconds=time.monotonic()-start,
                   peak=torch.cuda.max_memory_allocated(),temp=max(temps)))
    print("MULLING",i,phase,pin(result)[:12],result["ticks"],round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for i in map(int,sys.argv[4:]):run(Path(sys.argv[1]),Path(sys.argv[2]),i,sys.argv[3])
