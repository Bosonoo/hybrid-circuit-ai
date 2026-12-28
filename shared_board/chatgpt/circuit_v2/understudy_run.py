"""UNDERSTUDY. Compare the free author before and after the reader substitution."""
from pathlib import Path
from importlib import import_module
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
from matinee_cases import SOURCES,PANELS,seal,deck,pin
import matinee_cases as cases
from playroom_read import torch,fingerprint,read,save,sha,rows,LIMIT
TEST="9cda3e9c07aaf3d170364ecde5b3b49a97675fd84ca93a25c4d216d082ac93e2"


import matinee_run as stage
import understudy_prefix as score
ARMS=dict(playroom=("aligned",),longkeel=("three","twelve"),crossdraft=("entry","through"))
READERS=("practice","deploy")


def code(src):
    return dict(study=sha(Path(__file__)),exam=sha(Path(score.__file__)),prior=pin(stage.code(src)))


def place(h,name,i,a):
    assert h==h.resolve()and h.is_dir()and i in (1,2,3)and a in ARMS[name]
    p=h/"v2understudy28"/name/(a+str(i))
    assert p.resolve()==p and not any((q/".git").exists()for q in p.parents)
    return p


def reference(h,src,i,a):
    z=stage.place(h,src,i,a)
    x,y=(read(z/(v+".json"))for v in ("exam","repeat"))
    r,=[q for q in rows("runs","matinee"+src)if q["arm"]==a and q["seed"]==i]
    v=x["proof"]
    assert x["stamp"]==y["stamp"]==r["exam"]==pin(v)and y["proof"]==v
    assert r["repeat"]==sha(z/"repeat.json")and v["code"]==stage.code(src)
    assert v["deck"]==seal()==TEST
    packet,old=stage.confirm(h,src,i,a)
    assert v["parent"]==packet["exam"]and old["model"]["model"]==v["model"]
    # MATINEE keeps the model hash. Its verified parent keeps the full metadata.
    return dict(v,model=old["model"],scope=old["scope"],exam=x["stamp"])


def episodes(t,i,rev,watch):
    def order(v):return list(v)[::(-1 if rev else 1)]
    sessions={};log={}
    for start in order(range(0,48,12)):
        batch=deck(i)[start:start+12]
        opening,state=t.say([b["entry"]for b in batch],limit=LIMIT)
        for k in (opening["tape"]["ids"],opening["attempt"],opening["lexical"]):
            assert all(v==k[j^1]for j,v in enumerate(k))
        anchor=tuple(x[::2].repeat_interleave(2,0)for x in state)
        assert max(float((a-b).abs().max())for a,b in zip(state,anchor,strict=True))<1.e-4
        tag=fingerprint(anchor)
        trials={};block={}
        goals=score.answers(batch,i,t.lex)
        for k in order(PANELS):
            lines=[q["lines"][k]for q in batch]
            response,next1=t.say(lines,anchor,limit=LIMIT)
            mid=fingerprint(next1)
            second,final=t.say([v["later"]for v in batch],next1,limit=LIMIT)
            assert mid==fingerprint(next1)and tag==fingerprint(anchor)
            trials[k]=dict(ask=pin(lines),response=response,after=mid,later=second,end=fingerprint(final))
            if k!="cancel":
                block[k]=score.compare(t,lines,anchor,goals,response,rev)
                assert tag==fingerprint(anchor)and mid==fingerprint(next1)
            watch()
        log[start]=block
        sessions[start]=dict(deck=pin(batch),intro=opening,before=tag,
                             arms={k:trials[k]for k in PANELS})
    return [sessions[j]for j in range(0,48,12)],[log[j]for j in range(0,48,12)]


@torch.no_grad()
def run(h,out,src,i,a,phase):
    p=stage.parent(src)
    assert phase in ("exam","repeat")and seal()==TEST
    reverse=phase=="repeat"
    d=place(h,src,i,a)
    d.mkdir(exist_ok=True,parents=True)
    t0=time.monotonic()
    f=d/(phase+".json")
    ref=reference(h,src,i,a)
    if f.exists():
        z=read(f)
        assert z["proof"]["code"]==code(src)and pin(z["proof"])==z["stamp"]
        assert z["proof"]["snapshot"]==ref["exam"]
        if reverse:assert z["proof"]==read(d/"exam.json")["proof"]
        return
    temps=[]
    def watch():
        assert time.monotonic()-t0<3600 and shutil.disk_usage(h).free>17*2**30
        assert sum(v.stat().st_size for v in d.parent.parent.rglob("*")if v.is_file())<2**30
        temps.append(p.fit.guard(h,t0))
    watch()
    results={}
    for mode in READERS[::(-1 if reverse else 1)]:
        if mode=="deploy":
            t,info,scope=p.prepare(h,out,i,a,p.confirm(h,i,a),reverse,watch)
            assert info==ref["model"]and list(scope)==ref["scope"]
        else:
            t,info=p.author(h,out,i,a)
            assert info["trained"]==ref["model"]["trained"]and info["single"]==ref["model"]["snapshot"]
        tick=t.clock.ticks
        trials,log=episodes(t,i,reverse,watch)
        if mode=="deploy":assert trials==ref["trials"]
        assert fingerprint(t.net.state_dict())==info["model"]
        results[mode]=dict(model=info["model"],trials=trials,marks=log,
                    ticks=t.clock.ticks-tick,n=info["n"])
        print("UNDERSTUDY",src,i,a,phase,mode,results[mode]["ticks"],
               round(time.monotonic()-t0,2),flush=True)
        del t
        watch()
    proof=dict(source=src,seed=i,arm=a,code=code(src),snapshot=ref["exam"],deck=TEST,
          trained=ref["model"]["trained"],engine=str(torch.__version__),results=results)
    if reverse:assert proof==read(d/"exam.json")["proof"]
    watch()
    save(f,dict(proof=proof,stamp=pin(proof),seconds=time.monotonic()-t0,
                temp=max(temps),peak=torch.cuda.max_memory_allocated()))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    h,out=map(Path,sys.argv[1:3])
    name,phase=sys.argv[3:5]
    for value in sys.argv[5:]:
        for a in ARMS[name][::(-1 if phase=="repeat"else 1)]:run(h,out,name,int(value),a,phase)
