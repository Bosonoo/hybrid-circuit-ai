"""WORDFRONTLIVE. Full free answers and withdrawals, no injected control signals."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wordfront_cases as cases
from wordfront_cases import PANELS,FIRST,prompt,deck,pin,STAMP,audit
from wordfront_counts import ENDPOINT
import longkeel_read as main
from longkeel_read import torch,fingerprint,read,save,sha,LIMIT
from matinee_run import confirm
ARM="twelve"
ROOT="v2wordfrontlive28"


def code():
    return dict(deck=sha(Path(cases.__file__)),study=sha(Path(__file__)),parent=pin(main.code()))


def place(h,i):
    assert h.is_dir()and h.resolve()==h and i in (1,2,3)
    p=h/ROOT/str(i)
    assert p.resolve()==p and not any((q/".git").exists()for q in (p,*p.parents))
    return p


def episodes(t,parent,rev,watch):
    def order(v):return tuple(v)[::(-1 if rev else 1)]
    trial={}
    keys=[(p,b)for p in PANELS for b in (0,1)]
    for j in order(range(FIRST,96,12)):
        block=deck()[j:j+12]
        old=parent["data"][str(j//12)]
        opening,state=t.say([v[5]for v in block],limit=LIMIT)
        frozen=fingerprint(state)
        assert opening==old["opening"]and frozen==old["before"]
        assert all(torch.equal(x[::4].repeat_interleave(4,0),x)for x in state)
        tests={}
        for p,b in order(keys):
            question=[prompt(k,p,b)for k in range(j,j+12)]
            answer,after=t.say(question,state,limit=LIMIT)
            mid=fingerprint(after)
            later,final=t.say([v[7]for v in block],after,limit=LIMIT)
            assert mid==fingerprint(after)and frozen==fingerprint(state)
            values=dict(prefix=[],output=answer,next=later,initial=frozen,saved=mid,done=fingerprint(final))
            if not b and p in ENDPOINT:
                assert values==old["cases"][ENDPOINT[p]],(j,p)
            tests[p,b]=dict(panel=p,stop=b,prompt=pin(question),data=values)
            watch()
        trial[j]=dict(opening=opening,anchor=frozen,tests=[tests[k]for k in keys])
        print("WORDFRONTLIVE",j,t.clock.ticks,flush=True)
    return [trial[j]for j in sorted(trial)]


@torch.no_grad()
def run(h,out,i,phase):
    assert phase in ("exam","repeat")and audit()==STAMP and LIMIT==128
    rev=phase=="repeat"
    t0=time.monotonic()
    d=place(h,i)
    d.mkdir(exist_ok=True,parents=True)
    f=d/(phase+".json")
    if f.exists():
        x=read(f)
        assert x["proof"]["code"]==code()and pin(x["proof"])==x["stamp"]
        if rev:assert x["proof"]==read(d/"exam.json")["proof"]
        return
    temps=[]
    def watch():
        assert time.monotonic()-t0<3600 and shutil.disk_usage(h).free>17*2**30
        assert sum(v.stat().st_size for v in d.parent.rglob("*")if v.is_file())<2**30
        temps.append(main.fit.guard(h,t0))
    watch()
    record,parent=confirm(h,"longkeel",i,ARM)
    ref=main.confirm(h,i,ARM)
    t,info,scope=main.prepare(h,out,i,ARM,ref,rev,watch)
    assert info==parent["model"]and list(scope)==parent["scope"]
    tick=t.clock.ticks
    study=episodes(t,parent,rev,watch)
    assert fingerprint(t.net.state_dict())==info["model"]
    proof=dict(seed=i,arm=ARM,code=code(),deck=STAMP,model=info["model"],
       parent=record["exam"],trials=study,steps=t.clock.ticks-tick,limit=LIMIT,engine=str(torch.__version__))
    if rev:assert proof==read(d/"exam.json")["proof"]
    watch()
    mark=pin(proof)
    save(f,dict(proof=proof,stamp=mark,seconds=time.monotonic()-t0,
                temp=max(temps),peak=torch.cuda.max_memory_allocated()))
    print("WORDFRONTLIVE",i,phase,proof["steps"],mark[:12],round(time.monotonic()-t0,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for value in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(value),sys.argv[3])
