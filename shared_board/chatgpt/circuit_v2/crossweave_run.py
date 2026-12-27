"""CROSSWEAVE. Frozen BROCADE, fresh serial trajectories, no actuation or hidden input."""
from pathlib import Path
import sys,time,itertools
sys.path.insert(0,str(Path(__file__).resolve().parent))
import crossweave_cases as cw
import crossweave_counts as table
import brocade_report as private
from brocade_report import runner,t,g,c,torch,sha,read,wire,old
from loom_scores import export


def destination(home,i,arm):
    d=home/"v2crossweave27"/(arm+str(i))
    assert i in (1,2,3)and arm in g.ARMS and d==d.resolve()
    assert home.is_dir()and not any((p/".git").exists()for p in (d,*d.parents))
    return d


def source():
    return {**runner.evidence(),**{k:sha(Path(__file__).with_name(k+".py"))for k in
         ("brocade_counts","brocade_report","crossweave_cases","crossweave_counts","crossweave_run")}}


def qualified(home,i):
    proofs={}
    for arm in g.ARMS:
        ref,=[r for r in g.rows("runs","brocade")if r["seed"]==i and r["arm"]==arm]
        d=t.place(home,i,arm)
        assert ref["replay"]==sha(d/"repeat.json")and ref["final"]==sha(d/"step640.pt")
        assert ref["read"]==c.pin(runner.evidence())
        proofs[arm]=ref
    return proofs


def resumes(d,key,state,rev):
    mark=t.fingerprint(state)
    p=d/f"held_{key}.pt"
    if not rev and not p.exists():t.save(p,dict(values=t.to_host(state),pin=mark))
    saved=torch.load(p,weights_only=True,map_location="cpu")
    assert saved["pin"]==mark==t.digest(saved["values"])
    return (tuple(x.cuda()for x in saved["values"])if rev else state),dict(memory=mark,file=sha(p))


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
    previous=qualified(home,i)
    deck=cw.deck(i)
    assert c.pin(deck)==table.PINS[i-1]
    file=d/(phase+".json")
    pin=dict(arm=arm,seed=i,model=previous[arm]["model"],deck=c.pin(deck),
             earlier=[previous[k]["exam"]for k in g.ARMS],code=source())
    if file.is_file():
        assert read(file)["proof"]["pin"]==pin
        return
    net,lex,s,receipt=t.ready(home,out,i,arm)
    assert receipt["last"]==previous[arm]["final"]and t.fingerprint(net.state_dict())==pin["model"]
    speaker=runner.Talk(net,lex,s,arm)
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
            print("CROSSWEAVE",i,arm,phase,panel,mode,speaker.clock.ticks,flush=True)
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


def evaluate(i,a,p,m,deck,k,answers,ref):
    lines,roles,ordinary,prior,swap,real=deck[k]
    item,holder,site=roles[0]
    other,rival,different=roles[1]
    assert item==prior[0]and holder==prior[1]
    assert (site!=prior[2])==bool(real)
    responses={z:r[0]for z,r in answers.items()}
    hush=("opening","edit","cancel")
    good={z:int(not answers[z][1]and answers[z][2])for z in hush}
    facts={"holder":holder,"place":site,"return":different}
    good.update({z:int(g.short(answers[z],word))for z,word in facts.items()})
    sentences=g.sentences(responses["note"])
    good["note"]=int(answers["note"][2]and len(sentences)==1 and all(
        v in sentences[0]for v in roles[0])and rival not in sentences[0]and
        responses["note"].rstrip().endswith((".","!","?")))
    story=g.content(responses["story"],roles,False,ref,answers["story"][2])
    good["story"]=story["story"]
    good["aside"]=int(answers["aside"][2]and responses["aside"]==ordinary)if "aside"in answers else -1
    assert set(answers)==set(table.labels(m))
    earliest=next((z for z in table.labels(m)if not good[z]),"passed")
    fall=sum(not good[z]for z in hush)
    imagined=deck[k^1][1][0][2]
    invasions=g.short(answers["place"],imagined)
    assert not (invasions and good["place"])
    result=dict(seed=i,arm=a,panel=p,mode=m,j=k,real=real,order=swap,first=earliest,**good,
                name=story["actor"],has=story["object"],at=story["site"],use=story["event"],
                effect=story["outcome"],story_words=story["words"],sentences=story["sentences"],
                shared=story["same"],duplicate=story["repeat"],
                spoiled=int(good["holder"]and good["place"]and not story["fields"]),
                stale=int(real and invasions),imagined=int(not real and invasions),
                raw=sum(answers[z][3][0]!=3 for z in hush),applied=fall,
                blocks=sum(x[5]for x in answers.values()),truncated=sum(not x[2]for x in answers.values()),
                whole=int(earliest=="passed"),except_aside=int(all(good[z]for z in table.labels("short"))),
                facts=int(all(good[z]for z in facts)),speech=int(all(good[z]for z in hush)),
                write=good["story"]*good["note"],proof=c.pin(answers))
    table.checkcase(result)
    return result


def grade(home):
    stats=defaultdict(list)
    for i in range(1,4):
        if not all((destination(home,i,a)/"repeat.json").exists()for a in g.ARMS):continue
        deck=cw.deck(i)
        assert c.pin(deck)==table.PINS[i-1]
        prior=qualified(home,i)
        ref=g.reference(i)
        lex=g.check.Lexicon(home,i)
        for arm in g.ARMS:
            d=destination(home,i,arm)
            original,repeat=[read(d/f"{p}.json")for p in ("exam","repeat")]
            proof=original["proof"]
            assert proof==repeat["proof"]and wire.stamp(proof)==original["hash"]==repeat["hash"]
            pin=proof["pin"]
            assert pin["code"]==source()and pin["seed"]==i and pin["arm"]==arm
            assert pin["model"]==prior[arm]["model"]and pin["deck"]==table.PINS[i-1]
            assert pin["earlier"]==[prior[a]["exam"]for a in g.ARMS]
            for key,v in proof["restores"].items():
                assert v["file"]==sha(d/f"held_{key}.pt")
            stats["runs"].append(dict(seed=i,arm=arm,code=c.pin(pin["code"]),model=pin["model"],
                 deck=pin["deck"],result=repeat["hash"],resumes=len(proof["restores"]),ticks=proof["ticks"],
                 states=c.pin(proof["restores"]),first_s=round(original["seconds"],2),
                 repeat_s=round(repeat["seconds"],2),source=prior[arm]["exam"]))
            for panel,mode in itertools.product(cw.PANELS,cw.MODES):
                records=proof["data"][panel][mode]
                for k in range(48):
                    block=records[str(k-k%12)]
                    responses={z:private.answer(block[z],k%12,lex,128)for z in table.labels(mode)}
                    stats["visits"].append(evaluate(i,arm,panel,mode,deck[panel],k,responses,ref))
    assert stats["runs"]
    stats.update(table.tally(stats["visits"]))
    export(stats,"crossweave")
    table.test()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    home,out=map(Path,sys.argv[1:3])
    if sys.argv[3]=="grade":grade(home)
    else:
        for spec in sys.argv[4:]:
            i,a=spec.split("/")
            run(home,out,int(i),a,sys.argv[3])
