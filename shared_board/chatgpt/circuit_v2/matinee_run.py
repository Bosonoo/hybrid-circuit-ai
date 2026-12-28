"""MATINEE. Three independent trials from the exact same post-introduction state."""
from pathlib import Path
from importlib import import_module
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
from matinee_cases import SOURCES,PANELS,seal,deck,pin
import matinee_cases as cases
from playroom_read import torch,fingerprint,read,save,sha,rows,LIMIT
TEST="9cda3e9c07aaf3d170364ecde5b3b49a97675fd84ca93a25c4d216d082ac93e2"


def parent(source):
    assert source in SOURCES
    return import_module(source+"_read")


def code(source):
    return dict(deck=sha(Path(cases.__file__)),use=sha(Path(__file__)),base=pin(parent(source).code()))


def place(h,name,i,a):
    assert h==h.resolve()and h.is_dir()and name in SOURCES and i in (1,2,3)
    assert a in parent(name).ARMS
    p=h/"v2matinee28"/name/(a+str(i))
    assert p.resolve()==p and not any((x/".git").exists()for x in p.parents)
    return p


def confirm(h,src,i,a):
    p=parent(src)
    record,=[r for r in rows("runs",src)if r["arm"]==a and r["seed"]==i]
    d=p.place(h,i,a)
    x,y=(read(d/(v+".json"))for v in ("exam","repeat"))
    z=x["proof"]
    assert z==y["proof"]and x["stamp"]==y["stamp"]==pin(z)==record["exam"]
    assert z["code"]==p.code()and record["repeat"]==sha(d/"repeat.json")
    assert record["model"]==z["model"]["model"]and z["limit"]==LIMIT
    return record,z


def episodes(t,i,rev,watch):
    def order(v):return list(v)[::(-1 if rev else 1)]
    sessions={}
    for start in order(range(0,48,12)):
        batch=deck(i)[start:start+12]
        opening,state=t.say([b["entry"]for b in batch],limit=LIMIT)
        for k in (opening["tape"]["ids"],opening["attempt"],opening["lexical"]):
            assert all(v==k[j^1]for j,v in enumerate(k))
        anchor=tuple(x[::2].repeat_interleave(2,0)for x in state)
        assert max(float((a-b).abs().max())for a,b in zip(state,anchor,strict=True))<1.e-4
        tag=fingerprint(anchor)
        trials={}
        for k in order(PANELS):
            lines=[q["lines"][k]for q in batch]
            response,next1=t.say(lines,anchor,limit=LIMIT)
            mid=fingerprint(next1)
            second,final=t.say([v["later"]for v in batch],next1,limit=LIMIT)
            assert mid==fingerprint(next1)and tag==fingerprint(anchor)
            trials[k]=dict(ask=pin(lines),response=response,after=mid,later=second,end=fingerprint(final))
            watch()
        sessions[start]=dict(deck=pin(batch),intro=opening,before=tag,
                             arms={k:trials[k]for k in PANELS})
    return [sessions[j]for j in range(0,48,12)]


@torch.no_grad()
def run(h,out,src,i,a,phase):
    p=parent(src)
    assert phase in ("exam","repeat")and seal()==TEST
    rev=phase=="repeat"
    t0=time.monotonic()
    d=place(h,src,i,a)
    d.mkdir(exist_ok=True,parents=True)
    f=d/(phase+".json")
    if f.exists():
        x=read(f)
        assert x["proof"]["code"]==code(src)and x["stamp"]==pin(x["proof"])
        if rev:assert x["proof"]==read(d/"exam.json")["proof"]
        return
    temps=[]
    def watch():
        assert time.monotonic()-t0<3600 and shutil.disk_usage(h).free>17*2**30
        assert sum(v.stat().st_size for v in d.parent.parent.rglob("*")if v.is_file())<2**30
        temps.append(p.fit.guard(h,t0))
    watch()
    record,previous=confirm(h,src,i,a)
    ref=p.confirm(h,i,a)
    t,info,scope=p.prepare(h,out,i,a,ref,rev,watch)
    assert info==previous["model"]and list(scope)==previous["scope"]
    tick=t.clock.ticks
    study=episodes(t,i,rev,watch)
    assert fingerprint(t.net.state_dict())==info["model"]
    proof=dict(seed=i,arm=a,source=src,code=code(src),deck=TEST,model=info["model"],
       parent=record["exam"],trials=study,steps=t.clock.ticks-tick,limit=LIMIT,engine=str(torch.__version__))
    if rev:assert proof==read(d/"exam.json")["proof"]
    watch()
    mark=pin(proof)
    save(f,dict(proof=proof,stamp=mark,seconds=time.monotonic()-t0,
                temp=max(temps),peak=torch.cuda.max_memory_allocated()))
    print("MATINEE",src,i,a,phase,proof["steps"],mark[:12],round(time.monotonic()-t0,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    h,out=map(Path,sys.argv[1:3])
    name,phase=sys.argv[3:5]
    for value in sys.argv[5:]:
        for a in parent(name).ARMS[::(-1 if phase=="repeat"else 1)]:run(h,out,name,int(value),a,phase)
