"""OVERTURE probe. Fixed-trajectory diagnosis only. No reply or device is driven by this experiment."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import overture_read as archive
import firstbar_cases as c
from overture_read import torch,read,save,pin,rows,sha,fingerprint,fit
from firstbar_cases import deck,BRANCH,PAIRS,KINDS
from overture_teach import ARMS
from firstbar_run import region,beginning,numbers,exchange,read_prefix
from bookcloth_say import freeze,subject,recent

DECK="3c6ba5e95ee4a8c02695a002f8a178f71ba39969ca3cbb9b66e836ff5552233f"


def scripts():
    return {**archive.scripts(),**{k:sha(Path(__file__).with_name(k+".py"))for k in ("firstbar_cases","firstbar_run","overture_probe")}}


def path(home,i,a):
    assert a in ARMS and i in (1,2,3)
    dest=home/"v2overtureprobe28"/(a+str(i))
    assert dest==dest.resolve()and not any((x/".git").exists()for x in (dest,*dest.parents))
    return dest


def original(home,i,a):
    r,=[x for x in rows("writers","overture")if x["seed"]==i and x["arm"]==a]
    g,=[x for x in rows("runs","overture")if x["seed"]==i and x["arm"]==a]
    d=archive.path(home,i,a)
    x,y=[read(d/f"{k}.json")for k in ("exam","repeat")]
    v=x["proof"]
    assert y["proof"]==v and pin(v)==x["stamp"]==y["stamp"]==r["exam"]==g["exam"]
    assert r["repeat"]==sha(d/"repeat.json")and v["scripts"]==archive.scripts()
    assert g["events"]==pin(v["events"])and v["model"]["model"]==r["model"]
    return v


@torch.no_grad()
def run(home,out,i,a,phase):
    assert phase in ("exam","repeat")
    rev=phase=="repeat"
    def order(q):return list(q)[::-1]if rev else q
    began=time.monotonic()
    d=path(home,i,a)
    d.mkdir(parents=True,exist_ok=True)
    f=d/(phase+".json")
    old=original(home,i,a)
    if f.exists():
        r=read(f)
        assert r["digest"]==pin(r["proof"])and r["proof"]["files"]==scripts()and r["proof"]["exam"]==pin(old)
        if rev:assert r["proof"]==read(d/"exam.json")["proof"]
        return
    temps=[]
    def guard():
        temps.append(fit.guard(home,began))
        assert sum(p.stat().st_size for p in d.parent.rglob("*")if p.is_file())<2**30
        assert time.monotonic()-began<3600 and torch.cuda.max_memory_allocated()<6.5*2**30
    guard()
    t,model=archive.act(home,out,i,a)
    assert model==old["model"]and pin(c.cases(t.lex))==DECK
    held=region(t.clock)
    allowed=t.allowed.cpu()
    results={}
    for k in order((0,12)):
        block=deck()[k:k+12]
        obs=old["events"][str(k)]
        received,s=t.say([r[0]for r in block],None,limit=128,variant="both")
        assert received==obs["received"]and fingerprint(s)==obs["anchor"]
        memory={}
        for q in order(range(8)):
            past=obs["tasks"][BRANCH[q]]["output"]
            memory[q]=beginning(t,s,[r[2][q][0]for r in block],past)
        assert fingerprint(s)==obs["anchor"]
        for h in order(range(len(PAIRS))):
            checks=[c.pair(t.lex,j,h)for j in range(k,k+12)]
            prefix=[x["prefix"]for x in checks]
            for direction in order(range(2)):
                current,rival=PAIRS[h][::(-1 if direction else 1)]
                name=BRANCH[current]
                start=memory[current]
                other=memory[rival][0]
                point=obs["tasks"][name]["output"]
                snapshot=fingerprint(start)
                diff=(start[0][:,held]-other[:,held]).square().mean(1).sqrt().tolist()
                precise={}
                for method in order(KINDS):
                    guard()
                    r,state=read_prefix(t,start,other,point,method,prefix)
                    precise[method]=freeze(r),state
                    if method=="sham":continue
                    for b,x in enumerate(checks):
                        yes,no=x["choices"][::(-1 if direction else 1)]
                        for position,level in enumerate(("raw","final")):
                            row=dict(seed=i,arm=a,j=k+b,pair=h,side=direction,group=x["group"],branch=name,
                                  method=method,level=level,lead=len(prefix[b]),given=pin(prefix[b]),
                                  case=pin(x),yes=yes,no=no,internal=round(diff[b]*1.e9),
                                  state=state,distribution=freeze(r[b,position]),**numbers(r[b,position],yes,no,allowed))
                            results[k+b,h,direction,method,level]=row
                assert precise["sham"]==precise["own"]and fingerprint(start)==snapshot
        assert fingerprint(s)==obs["anchor"]
    assert len(results)==2016 and fingerprint(t.net.state_dict())==model["model"]
    data=[results[k]for k in sorted(results)]
    proof=dict(seed=i,arm=a,files=scripts(),model=model["model"],deck=DECK,exam=pin(old),
               events=pin(old["events"]),ticks=t.clock.ticks,items=data)
    if rev:assert proof==read(d/"exam.json")["proof"]
    guard()
    save(f,dict(proof=proof,digest=pin(proof),seconds=time.monotonic()-began,
                  peak=torch.cuda.max_memory_allocated(),warm=max(temps)))
    print("OVERTURE probe",i,a,phase,len(data),pin(proof)[:12],flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for arg in (sys.argv[4:][::-1]if sys.argv[3]=="repeat"else sys.argv[4:]):
        i,a=arg.split("/")
        run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),a,sys.argv[3])
