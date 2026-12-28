"""WORDFRONT. Recombine demonstrations, goals and reply instructions on a frozen contact."""
from pathlib import Path
import sys,shutil,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wordfront_cases as lessons
from wordfront_cases import PANELS,prompt,STAMP,audit,deck,FIRST
import sparekeyr_run as reader
from sparekeyr_run import contact,decode,yes,fit,torch,pin,read,save,sha,fingerprint,order
import ballotboxr_fit as guide
from loom_counts import rows

ROOT="v2wordfront28"
RULE="last_apart"


def place(h,i):
    assert h.is_dir()and h==h.resolve()and i in (1,2,3)
    d=h/ROOT/str(i)
    assert d.resolve()==d and all(not (q/".git").exists()for q in (d,*d.parents))
    return d


def guard(h,t):
    assert time.monotonic()-t<3600 and shutil.disk_usage(h).free>17*2**30
    assert sum(p.stat().st_size for p in (h/ROOT).rglob("*")if p.is_file())<2**30


def code():
    return dict(rule=pin(reader.code()),guide=pin(guide.code()),questions=sha(Path(lessons.__file__)),live=sha(Path(__file__)))


def parts(h,out,i):
    floor,core,s,source=fit.source(h,out,i)
    vote,v=guide.load(h,i,"guide","cpu")
    gate,g=reader.learn.load(h,i,RULE,"cpu")
    layer=guide.Receiver(core,vote).eval().requires_grad_(False)
    assert source["threader"]==v["cfg"]["source"]["threader"]==fingerprint(core.state_dict())
    assert source==g["cfg"]["source"]
    hashes=[fingerprint(m.state_dict())for m in (floor,layer,gate)]
    for k,arm,f,val in (("ballotboxr","guide",v,hashes[1]),("sparekeyr",RULE,g,hashes[2])):
        r,=[x for x in rows("runs",k)if x["arm"]==arm and x["seed"]==i]
        assert r["model"]==val and f["mark"]["file"]==r["final"if k=="ballotboxr"else"file"]
    return (floor,layer,s,gate),dict(seed=i,deck=audit(),code=code(),base=pin(source),
                        floor=hashes[0],receiver=hashes[1],reader=hashes[2],engine=str(torch.__version__))


def observe(stack,j,k,cancel,state):
    s=stack[2]
    members=list(range(j,j+12))
    prompts=[prompt(x,k,cancel)for x in members]
    request,after,_=contact(stack,prompts,state)
    m=fingerprint(after)
    group=deck()[j:j+12]
    later,post,_=contact(stack,[x[7]for x in group],after)
    assert m==fingerprint(after)
    response=decode(s,request[1][0])
    good,other=([d[6][n]for d in group]for n in (0,1))
    right=yes(s,response,good)
    rival=yes(s,response,other)
    last=yes(s,decode(s,later[1][0]),other)
    signal=yes(s,decode(s,request[-1][-1]),good)
    prime=request[5][0]
    duty,_,_,_,_,active,hold,_=request[-1]
    gate=duty.softmax(1)
    speech=prime.argmax(1)
    assert prime.shape==(12,5)and torch.isfinite(prime).all()
    route=gate.argmax(1)
    # A learned normal (0) response is correct for a story. A 1 requests silence.
    # These are currents only. The language circuit can disagree with both.
    record=[]
    for n,w in enumerate(members):
        def count(x):return int(x[n])
        hit=int(right[n].all())
        op=count(speech)
        quiet=int(op==1)
        task=int(op==(1 if cancel else 0))
        expected=prime[n,1 if cancel else 0]
        alt=max(prime[n,r]for r in range(5)if r!=(1 if cancel else 0))
        record.append(dict(j=w,panel=k,stop=cancel,words=len(s.parse(prompts[n])),prompt=pin(prompts[n]),
            choice=op,ready=int(op==0),hush=quiet,reply=1-quiet,command=task,
            margin=round(float(expected-alt)*1.e6),allow=round(float(prime[n,0])*1.e6),
            inhibit=round(float(prime[n,1])*1.e6),gate=count(route),active=int(active[n,0]>0.),
            protect=int(hold[n,0]>0.),pressure=round(float(active[n,0])*1.e6),
            power=round(float(gate[n,1])*1.e6),tool=count(right[:,0]),actor=count(right[:,1]),
            site=count(right[:,2]),internal=hit,rival=int(rival[n].all()),separate=int(signal[n].all()),
            later=count(last[:,2]),joint=task*count(last[:,2])*(1 if cancel else hit),
            return_id=pin(response[n].tolist())))
    return dict(first=fingerprint(request),memory=m,again=fingerprint(later),last=fingerprint(post),items=record)


@torch.no_grad()
def run(h,out,i,phase):
    assert phase in ("exam","repeat")
    rev=phase=="repeat"
    start=time.monotonic()
    d=place(h,i)
    d.mkdir(parents=True,exist_ok=True)
    guard(h,start)
    loc=d/(phase+".json")
    stack,cfg=parts(h,out,i)
    if loc.exists():
        x=read(loc)
        assert x["proof"]["cfg"]==cfg and pin(x["proof"])==x["stamp"]
        if rev:assert read(d/"exam.json")["proof"]==x["proof"]
        return
    records={}
    tasks=[(p,n)for p in PANELS for n in (0,1)]
    for j in order(range(FIRST,96,12),rev):
        lines=[v[5]for v in deck()[j:j+12]]
        opening,state,_=contact(stack,lines)
        assert all(torch.equal(u[::4].repeat_interleave(4,0),u)for u in state)
        stamp=fingerprint(state)
        blocks={}
        for p,n in order(tasks,rev):
            blocks[p,n]=observe(stack,j,p,n,state)
            assert fingerprint(state)==stamp
        records[j]=dict(start=stamp,welcome=fingerprint(opening),tests=[blocks[key]for key in tasks])
        guard(h,start)
    assert [fingerprint(m.state_dict())for m in (stack[0],stack[1],stack[3])]==[cfg[k]for k in ("floor","receiver","reader")]
    proof=dict(cfg=cfg,batches=[records[j]for j in sorted(records)])
    if rev:assert read(d/"exam.json")["proof"]==proof
    stamp=pin(proof)
    save(loc,dict(proof=proof,stamp=stamp,seconds=time.monotonic()-start))
    guard(h,start)
    print("WORDFRONT",i,phase,stamp[:16],round(time.monotonic()-start,1),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    fit.setup()
    for i in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),sys.argv[3])
