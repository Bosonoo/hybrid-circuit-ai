"""CROSSWEAVER. The original uninterrupted visits for later 52M writers."""
from pathlib import Path
from collections import defaultdict
import sys,time,itertools
sys.path.insert(0,str(Path(__file__).resolve().parent))
from crossweave_run import (cw,table,private,torch,t,g,c,wire,old,sha,read,resumes,evaluate,export)
from crossweaver_counts import STUDY,compare,verify
import bobbin_read as bobbin
import patchwork_read as patchwork
import canticle_read as canticle
from bobbin_say import Talk
READ={"focus":bobbin,"mixed":patchwork,"linked":canticle}


def destination(home,i,arm):
    d=home/"v2crossweaver27"/(arm+str(i))
    assert i in (1,2,3)and arm in STUDY and d==d.resolve()
    assert home.is_dir()and not any((p/".git").exists()for p in (d,*d.parents))
    return d


def source(a):
    return {**READ[a].evidence(),**{k:sha(Path(__file__).with_name(k+".py"))for k in
          ("brocade_counts","brocade_report","crossweave_cases","crossweave_counts","crossweave_run",
           "crossweaver_counts","crossweaver_run")}}


def qualified(home,i,a):
    ref,=[r for r in g.rows("runs",STUDY[a])if r["seed"]==i and r["arm"]==a]
    d=READ[a].fit.place(home,i,a)
    assert ref["replay"]==sha(d/"repeat.json")and ref["final"]==sha(d/"step640.pt")
    assert ref["read"]==c.pin(READ[a].evidence())
    return ref


@torch.no_grad()
def run(home,out,i,arm,phase):
    before=time.monotonic()
    temps=[]
    rev=phase=="repeat"
    assert phase in ("exam","repeat")
    d=destination(home,i,arm)
    d.mkdir(exist_ok=True,parents=True)
    def watch():
        temps.append(t.guard(home,before))
        assert sum(p.stat().st_size for p in d.iterdir()if p.is_file())<96*2**20
    watch()
    previous=qualified(home,i,arm)
    deck=cw.deck(i)
    assert c.pin(deck)==table.PINS[i-1]
    file=d/(phase+".json")
    pin=dict(arm=arm,seed=i,model=previous["model"],deck=c.pin(deck),
             earlier=previous["exam"],code=source(arm))
    if file.is_file():
        assert read(file)["proof"]["pin"]==pin
        return
    net,lex,s,receipt=READ[arm].fit.ready(home,out,i,arm)
    assert receipt["last"]==previous["final"]and t.fingerprint(net.state_dict())==pin["model"]
    speaker=Talk(net,lex,s,'focus')
    jobs={}
    resume={}
    for panel in old.order(cw.PANELS,rev):
        jobs[panel]={}
        for mode in old.order(cw.MODES,rev):
            jobs[panel][mode]={}
            for b in old.order(range(0,cw.N,12),rev):
                watch()
                section=deck[panel][b:b+12]
                # The scored transition receives the observed text only.
                stream=list(zip(*(z[0]for z in section),strict=True))
                arr={}
                live=None
                for j,line in enumerate(stream):
                    if j==2 and mode=="short":continue
                    output,live=speaker.say(line,live)
                    arr[cw.LABELS[j]]=output
                    if j==3:
                        key=f"{panel}_{mode}_{b}"
                        live,resume[key]=resumes(d,key,live,rev)
                jobs[panel][mode][str(b)]=arr
            print("CROSSWEAVER",i,arm,phase,panel,mode,speaker.clock.ticks,flush=True)
        for b in range(0,cw.N,12):
            x,y=(jobs[panel][a][str(b)]for a in cw.MODES)
            assert all(x[k]==y[k]for k in ("opening","holder"))
    ans=dict(pin=pin,data=jobs,restores=resume,ticks=speaker.clock.ticks)
    assert len(resume)==16 and t.fingerprint(net.state_dict())==pin["model"]
    if rev:assert ans==read(d/"exam.json")["proof"]
    watch()
    t.save(file,dict(proof=ans,hash=wire.stamp(ans),seconds=time.monotonic()-before,
                     gpu=max(temps),peak=torch.cuda.max_memory_allocated()))
    watch()


def grade(home):
    stats=defaultdict(list)
    for i in range(1,4):
        arms=[a for a in STUDY if(destination(home,i,a)/"repeat.json").exists()]
        if not arms:continue
        deck=cw.deck(i)
        assert c.pin(deck)==table.PINS[i-1]
        ref=g.reference(i)
        lex=g.check.Lexicon(home,i)
        for arm in arms:
            prior=qualified(home,i,arm)
            d=destination(home,i,arm)
            original,repeat=[read(d/f"{p}.json")for p in ("exam","repeat")]
            proof=original["proof"]
            assert proof==repeat["proof"]and wire.stamp(proof)==original["hash"]==repeat["hash"]
            pin=proof["pin"]
            assert pin["code"]==source(arm)and pin["seed"]==i and pin["arm"]==arm
            assert pin["model"]==prior["model"]and pin["deck"]==table.PINS[i-1]
            assert pin["earlier"]==prior["exam"]
            for key,v in proof["restores"].items():
                assert v["file"]==sha(d/f"held_{key}.pt")
            stats["runs"].append(dict(seed=i,arm=arm,code=c.pin(pin["code"]),model=pin["model"],
                 deck=pin["deck"],result=repeat["hash"],resumes=len(proof["restores"]),ticks=proof["ticks"],
                 states=c.pin(proof["restores"]),first_s=round(original["seconds"],2),
                 repeat_s=round(repeat["seconds"],2),source=prior["exam"]))
            for panel,mode in itertools.product(cw.PANELS,cw.MODES):
                records=proof["data"][panel][mode]
                for k in range(48):
                    block=records[str(k-k%12)]
                    responses={z:private.answer(block[z],k%12,lex,128)for z in table.labels(mode)}
                    stats["visits"].append(evaluate(i,arm,panel,mode,deck[panel],k,responses,ref))
    assert stats["runs"]
    stats.update(compare(stats["runs"],stats["visits"]))
    export(stats,"crossweaver")
    verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    home,out=map(Path,sys.argv[1:3])
    if sys.argv[3]=="grade":grade(home)
    else:
        for spec in sys.argv[4:]:
            i,a=spec.split("/")
            run(home,out,int(i),a,sys.argv[3])
