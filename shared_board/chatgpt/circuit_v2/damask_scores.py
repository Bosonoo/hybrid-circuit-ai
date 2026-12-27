"""DAMASK. Verify independent free-output runs, then grade complete and partial histories."""
from pathlib import Path
import sys,os
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import damask_run as job
from damask_run import study,bl,base,wire,course,read,q,c,w,digest,sha,torch,freeze,Tokenizer
import damask_counts as stats
import shuttle
from shuttle import cs,bs,score


def examination(out,i,a,f,ref,source,cm,mask):
    d=study.folder(out,i,a)
    exam,repeated=[read(d/f"{n}.json")for n in ("exam","repeat")]
    paper=exam["proof"]
    assert paper==repeated["proof"]
    assert all(0<t["seconds"]<14400 and t["peak"]<=6.5*2**30 and t["temperature"]<86 for t in (exam,repeated))
    spec=paper["pin"]
    assert spec["parent"]==wire.PARENTS[i-1] and spec["fit"]==ref
    assert spec["arm"]==a and spec["code"]==job.source() and spec["seed"]==i
    assert spec["mask"]==freeze(torch.tensor(mask,dtype=torch.bool))
    assert spec["full"]==study.PINS[i-1] and spec["clock"]==cm["pin"]["clock"]
    assert spec["old"]==wire.stamp(source) and spec["story"]==wire.stamp(cm)
    assert digest(f.state_dict())==spec["fit"]["state"]
    assert source["pin"]["current"]["last"]==spec["fit"]["base"]
    assert source["pin"]["current"]==cm["pin"]["checkpoint"]
    held=paper["resume"]
    x=d/"ongoing.pt"
    assert sha(x)==held["file"]
    state=torch.load(x,map_location="cpu",weights_only=True)
    assert held["tag"]==state["valid"]==digest((state["body"],state["matrix"]))
    assert state["body"].shape==(12,28197)and state["matrix"].shape==(12,64,256)
    assert paper["panels"]["novel"]["0"]["steps"][2]["bank"]==freeze(state["matrix"])
    assert paper["panels"]["novel"]["0"]["steps"][2]["tape"]["end"]==freeze(state["body"])
    if a=="original":
        assert paper["ordinary"]==source["ordinary"]
        for k,z in paper["panels"]["serial"].items():
            assert z["steps"]==source["serial"]["rows"][k]["events"]
        for k,z in paper["panels"]["write"].items():
            assert z==cm["scores"][k]["arms"]["joint"]
    info=dict(seed=i,arm=a,proof=wire.stamp(paper),exam=sha(d/"exam.json"),repeat=sha(d/"repeat.json"),
          model=ref["state"],code=wire.stamp(spec["code"]),parent=spec["parent"],state=held["file"],
          checkpoint=ref.get("final",ref["base"]),pilot=ref.get("resume","none"),
          fit=ref.get("fit","none"),clock=wire.stamp(spec["clock"]),tick_model=spec["version"],
          ticks=paper["ticks"],degrees=max(exam["temperature"],repeated["temperature"]),
          peak=max(exam["peak"],repeated["peak"]),seconds=exam["seconds"],replay=repeated["seconds"],
          exam_set=spec["full"],prior=spec["old"],story=spec["story"],start=ref["base"])
    return info,paper


def learn(out,i,a):
    d=study.folder(out,i,a)
    job=read(d/"fit.json")
    pilot=read(d/"pre.json")
    assert job["config"]==pilot["config"]and job["tape"][:110]==pilot["tape"]
    assert all(0<r["elapsed"]<14400 for r in (job,pilot))
    pools=q.course(i)
    for j,r in enumerate(job["tape"],1):
        assert r["step"]==j and q.old.digest(course.lesson(i,j,pools))==r["digest"]
        yield dict(seed=i,arm=a,**{k:v for k,v in r.items()if k not in ("inputs","output","model","opt")})


def numeric(i,a,s,mask,kind,examples,blocks):
    for j,row in enumerate(examples):
        z=blocks[str(j//12)]["steps"]
        flags=defaultdict(int)
        accepted=[]
        seek=list(s.ids(row[1][2]))+[3]if kind!="serial"else None
        for k,(r,expected)in enumerate(zip(z,row[1],strict=True)):
            sent,raw,bad=score.outcome(r,j%12,mask)
            accepted.append(sent)
            desired=(list(s.ids(expected)) if expected else [])+[3]
            for n,bit in (("exact",sent==desired),("raw",raw==desired),("blocked",bool(bad)),
                     ("tied",r["ties"][j%12]),("silent",sent==[3]),("repeat",seek==sent)):
                flags[n]+=int(bit)<<k
        common=dict(seed=i,arm=a,j=j,complete=int(flags["exact"]==(1<<len(z))-1),**flags)
        if kind=="serial":yield common
        else:
            yield dict(panel=kind,exam=q.old.digest(row),place=wire.stamp(accepted[5]),
                       transfer=row[4],real=row[5],**common)


@torch.no_grad()
def grade(home,out):
    assert sys.flags.isolated and not sys.flags.optimize
    assert os.environ["CIRCUIT_V2_HOME"]==str(out)
    tok=Tokenizer.from_file(str(home/"v2books/edition1/alphabet.json"))
    assert wire.digest(home/"v2books/edition1/alphabet.json")==wire.ALPHABET
    tab=defaultdict(list)
    for i in (1,2,3):
        arms=[a for a in course.ARMS if (study.folder(out,i,a)/"repeat.json").is_file()]
        if not arms:continue
        core,s=base.setup(home,i)
        loc=bl.root(out,"prior")
        _,source=score.authenticate(loc,i,"normal",bs.runner)
        _,cm,_,_=cs.load_pair(out,i)
        old=score.verify_ordinary(home,i)
        tasks=job.collection(i)
        mask=read(home/f"v2seafoldcourse{i}"/"queries.json")["legal"]
        for a in arms:
            f,ref=study.load(s,out,i,a)
            info,paper=examination(out,i,a,f,ref,source,cm,mask)
            if a!="original":
                d=study.folder(out,i,a)
                info.update(pre=read(d/"pre.json")["seconds"],training=read(d/"fit.json")["seconds"],
                        replay_updates=10)
                tab["learning"]+=list(learn(out,i,a))
            else:info.update(pre=0,training=0,replay_updates=0)
            tab["runs"].append(info)
            tab["prior"]+=list(score.summarize_old(paper,i,a,mask,old))
            panels=paper["panels"]
            for k in (*course.PANELS,"serial"):
                dest="serial"if k=="serial"else "items"
                tab[dest]+=list(numeric(i,a,s,mask,k,tasks[k],panels[k]))
            scenes=tasks["write"]
            histories=dict(scores={k:dict(arms=dict(joint=v))for k,v in panels["write"].items()})
            latent={r["j"]:r for r in shuttle.assay(i,f,s,"write",scenes,histories,tok,mask)if r["kind"]=="story"}
            assert len(latent)==48
            for j,v in enumerate(scenes):
                report=panels["write"][str(j//12)]["steps"]
                item=cs.score(tok,report,mask,v,j%12)
                l=latent[j]
                assert l["spoken"]==item["consistent"]
                tab["write"].append(dict(seed=i,j=j,arm=a,**item,
                   **{k:l[k]for k in ("address","old_address","depth","earlier","empty","mode")}))
            print("DAMASK",i,a,info["proof"][:16],flush=True)
        del core,s
    assert tab["runs"]
    tab.update(stats.calculate(tab))
    score.export(tab,"damask")
    stats.test()


if __name__=="__main__":
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    grade(*map(Path,sys.argv[1:3]))
