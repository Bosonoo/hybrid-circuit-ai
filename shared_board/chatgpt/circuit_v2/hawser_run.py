"""HAWSER. Keep both versions of the prefix and vary which state component returns."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import cargolive_run as base
from cargolive_run import cell,torch,fit,read,sha,pin,save,fingerprint,rows,visit,deck,LIMIT

ROOT="v2hawser28"
PAIRS=(("four","early"),("scatter","crowded"))
# Bits are writer, association contents. One = recent demonstration.
CROSS={"remote":(0,0),"writer":(1,0),"association":(0,1),"recent":(1,1)}


def code():
    return dict(base=pin(base.code()),script=sha(Path(__file__)))


def place(h,i):
    p=h/ROOT/str(i)
    assert i in (1,2,3)and p==p.resolve()and h==h.resolve()and h.is_dir()
    assert not any((q/".git").exists()for q in p.parents)
    return p


def source(h,i):
    d=base.place(h,i,"register")
    x,y=[read(d/(p+".json"))for p in ("exam","repeat")]
    r,=[v for v in rows("runs","cargolive")if v["seed"]==i and v["arm"]=="register"]
    z=x["proof"]
    assert z==y["proof"]and pin(z)==x["stamp"]==y["stamp"]==r["exam"]
    assert r["repeat"]==sha(d/"repeat.json")
    cfg=z["cfg"]
    assert cfg["scripts"]==base.code()and cfg["model"]==r["model"]and cfg["deck"]==base.DECK
    assert cfg["n"]==52733417 and cfg["extra"]==4096
    return z


def merge(states,b,m):
    assert len(states)==2 and all(len(u)==4 for u in states)
    return tuple(t.clone()for t in (states[b][0],*states[m][1:]))


def study(t,src,rev,watch):
    def order(v):
        seq=list(v)
        return seq[::-1]if rev else seq
    results={}
    for k in order(range(4,8)):
        batch=deck()[12*k:12*k+12]
        cache={():None}
        star={}
        answers={}
        for r,p in order(PAIRS):
            for panel in order((r,p)):
                old=src[str(k)][panel]
                lines=[visit(z,panel)[0]for z in batch]
                steps=list(zip(*lines,strict=True))
                path=()
                for line,record in zip(steps[:-1],old["prefix"],strict=True):
                    here=(*path,line)
                    if here not in cache:
                        a,state=t.say(list(line),cache[path],limit=LIMIT)
                        cache[here]=state
                        star[here]=(a,fingerprint(state))
                    assert star[here][0]==record
                    path=here
                assert star[path][1]==old["initial"]==fingerprint(cache[path])
                answers[panel]=(cache[path],steps[-1],tuple(tuple(sorted(v))for v in zip(*path,strict=True)))
                watch()
            assert answers[r][1:]==answers[p][1:]
            states=(answers[p][0],answers[r][0])
            cue=list(answers[r][1])
            block={}
            for arm in order(CROSS):
                writer,store=CROSS[arm]
                prior=merge(states,writer,store)
                start=fingerprint(prior)
                answer,after=t.say(cue,prior,limit=LIMIT)
                saved=fingerprint(after)
                later,last=t.say([v[7]for v in batch],after,limit=LIMIT)
                assert start==fingerprint(prior)and saved==fingerprint(after)
                before=src[str(k)][(p,r)[writer]]
                donor=src[str(k)][(p,r)[store]]
                if writer==store:
                    assert before["output"]==answer and before["follow"]==later
                    assert before["saved"]==saved and before["end"]==fingerprint(last)
                    assert before["initial"]==start
                assert answer["tape"]["start"]==before["output"]["tape"]["start"]
                for q in ("signals","input","drive","prime","mass","read","force","subject","lexical","bank","score","choice"):
                    assert answer[q]==donor["output"][q],q
                block[arm]=dict(initial=start,output=answer,saved=saved,follow=later,end=fingerprint(last))
                watch()
            results.setdefault(str(k),{})[r]=block
        assert all(check==fingerprint(cache[path])for path,(_,check)in star.items())
        print("HAWSER",k,t.clock.ticks,flush=True)
    return results


@torch.no_grad()
def run(h,out,i,phase):
    assert phase in ("exam","repeat")and base.seal()==base.DECK
    rev=phase=="repeat"
    begin=time.monotonic()
    temps=[]
    def watch():
        assert time.monotonic()-begin<3600 and shutil.disk_usage(h).free>=17*2**30
        assert sum(v.stat().st_size for v in (h/ROOT).rglob("*")if v.is_file())<2**30
        temps.append(fit.guard(h,begin))
    watch()
    x=source(h,i)
    parent,_=base.approved(h,i)
    assert x["cfg"]["parent"]==pin(parent)
    cfg=dict(seed=i,parent=pin(x),model=x["cfg"]["model"],code=code(),engine=str(torch.__version__))
    d=place(h,i)
    d.mkdir(parents=True,exist_ok=True)
    dest=d/(phase+".json")
    if dest.exists():
        z=read(dest)
        assert z["proof"]["cfg"]==cfg and z["stamp"]==pin(z["proof"])
        if rev:assert z["proof"]==read(d/"exam.json")["proof"]
        return
    t=cell.Writer(base.origin(h,out,i,parent,rev,watch),"register")
    step=t.clock.ticks
    result=study(t,x["data"],rev,watch)
    assert fingerprint(t.net.state_dict())==cfg["model"]
    proof=dict(cfg=cfg,data=result,ticks=t.clock.ticks-step)
    if rev:assert proof==read(d/"exam.json")["proof"]
    watch()
    save(dest,dict(proof=proof,stamp=pin(proof),seconds=time.monotonic()-begin,
                  peak=torch.cuda.max_memory_allocated(),temp=max(temps)))
    print("HAWSER",i,phase,pin(proof)[:12],proof["ticks"],round(time.monotonic()-begin,1),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for i in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),sys.argv[3])
