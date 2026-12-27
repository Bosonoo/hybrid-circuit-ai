"""LATCHKEY. Full replies using original and modified pointer from the same post-account state."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import latchkey_cases as w
import latchkey_probe as probe
from latchkey_counts import DECK
import threader2_run as u
from threader2_run import pin,read,sha,save,fit,old,torch,rows,SHORTER
import latchkey_say as change

MODES=("still","field")


def files():
    return {**u.names(),**probe.stamp(),**{n:sha(Path(__file__).with_name(n+".py"))for n in
                      ("latchkey_say","latchkey_read")}}


def take(home,i,a):
    assert i in (1,2,3)and a in w.ARMS
    folder=probe.path(home,i)/a
    assert folder==folder.resolve()
    folder.mkdir(parents=True,exist_ok=True)
    return folder


def visit(talk,back,watch):
    records={}
    tasks=w.deck()
    assert pin(tasks)==DECK
    for j in old.order(range(0,len(tasks),12),back):
        part=tasks[j:j+12]
        watch()
        intro=[row[2]for row in part]
        first,base=talk.say(intro,limit=SHORTER)
        mark=fit.fingerprint(base)
        smoke,state=change.Talk.say(talk,intro,limit=SHORTER)
        assert first==smoke and mark==fit.fingerprint(state)
        tests={}
        for k in old.order((0,1),back):
            article=[q[4][k]for q in part]
            texts=[[q["named"][h][0]for q in article]for h in (0,1)]
            texts.append([q["quiet"][0][0]for q in article])
            choices={}
            for m in old.order(MODES,back):
                watch()
                state=base
                branch=[]
                for line in texts:
                    if m=="field":utter,state=change.Talk.say(talk,line,state,limit=SHORTER)
                    else:utter,state=talk.say(line,state,limit=SHORTER)
                    branch.append(utter)
                assert fit.fingerprint(base)==mark
                choices[m]=dict(turns=branch,ending=fit.fingerprint(state))
            assert choices["field"]["turns"][0]["score"]==choices["still"]["turns"][0]["score"]
            tests[str(k)]=choices
        records[str(j)]=dict(opening=first,origin=mark,tests=tests)
    return records


@torch.no_grad()
def run(home,out,i,arm,phase):
    assert phase in ("exam","repeat")and arm in w.ARMS
    t=time.monotonic()
    d=take(home,i,arm)
    dest=d/(phase+".json")
    if dest.exists():
        doc=read(dest)
        assert doc["proof"]["source"]==files()and pin(doc["proof"])==doc["mark"]
        if phase=="repeat":assert doc["proof"]==read(d/"exam.json")["proof"]
        return
    row,=[r for r in rows("runs","latchkey")if r["seed"]==i and r["arm"]==arm]
    proof=read(d.parent/"back.json")["proof"]
    assert row["exam"]==pin(proof)and row["repeat"]==sha(d.parent/"back.json")and proof["scripts"]==probe.stamp()
    temps=[]
    def watch():
        temps.append(fit.old.status(home,t))
        assert torch.cuda.max_memory_allocated()<6.5*2**30
        assert sum(r.stat().st_size for r in d.iterdir()if r.is_file())<128*2**20
    watch()
    actor,model=u.actor(home,out,i,arm)
    assert row["model"]==fit.fingerprint(actor.net.threader.state_dict())
    x=actor.clock.ticks
    payload=visit(actor,phase=="repeat",watch)
    info=dict(seed=i,arm=arm,model=model,source=files(),exam=row["exam"],deck=DECK,limit=SHORTER,
              ticks=actor.clock.ticks-x,history=payload,engine=str(torch.__version__))
    assert fit.fingerprint(actor.net.state_dict())==model["model"]
    if phase=="repeat":assert info==read(d/"exam.json")["proof"]
    watch()
    save(dest,dict(proof=info,mark=pin(info),peak=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-t,temp=max(temps)))
    print("LATCHKEY",i,arm,phase,info["ticks"],pin(info)[:16],round(time.monotonic()-t,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    assert list(rows("gate","latchkey"))[0]["admit"]==1
    for tag in sys.argv[4:]:
        i,a=tag.split("/")
        run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),a,sys.argv[3])
