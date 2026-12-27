"""GUESTWORD. Frozen subject competition on two locked synthetic exams."""
from pathlib import Path
import sys,time,statistics
sys.path.insert(0,str(Path(__file__).resolve().parent))
import byname_fit as fit
import byname_measure as old
import guestword_cell as cell
import guestword_cases as c
from byname_measure import order,pin,sha,torch,read,save,guard,output,rows,ADDR,lab,fingerprint
from guestword_cases import PANELS,WAYS,SETS,METHODS,STEPS_TO_ASK

DECK="a04daa473c54aa3ae99bbe6060dbe25b0aedd31bbbcf48cc4b4486e7c26708de"


def scripts():
    return {**old.scripts(),**{k:sha(Path(__file__).with_name(k+".py"))for k in
       ("byname_measure","guestword_cell","guestword_cases","guestword_run","bynamer_cases")}}


def parent(home,i):
    layer,gate,s,meta=old.parent(home,i)
    layer,_,_=fit.load(home,i,"keep",layer)
    d=fit.path(home,i,"keep")
    proof=read(d/"exam.json")["proof"]
    assert proof["model"]==fingerprint(layer.state_dict())and proof["scripts"]==old.scripts()
    row,=[r for r in rows("runs","byname")if r["seed"]==i and r["arm"]=="keep"]
    assert pin(proof)==row["exam"]
    assert c.digest()==DECK
    c.verify_words(s)
    labels=sorted(set(c.TEST)|c.prior.holdout()|set(c.former.TEST))
    assert torch.unique(lab.code(s,[labels])[0,:,:ADDR],dim=0).size(0)==len(labels)
    assert all(len(s.ids(x))<=4 for q in c.deck()for t in q["roles"]for x in t)
    return layer,gate,s,dict(**meta,initial=row["exam"],model=proof["model"],deck=DECK,version=pin(scripts())),proof


def path(home,i):
    d=home/"v2guestword28"/str(i)
    assert i in (1,2,3)and d==d.resolve()and all(not (u/".git").exists()for u in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def series(floor,gate,s,panel,which,method,timer):
    deck=[c.setup(which,panel,j)for j in range(48)]
    n=deck[0]["first"]
    memory=floor.initial(len(deck))
    subject=cell.empty(memory)
    steps=[]
    roots=[]
    details=[]
    for k in range(len(deck[0]["lines"])):
        seen=s.lines([v["lines"][k]for v in deck])
        args=(floor,gate,memory,seen,subject)
        start=time.perf_counter_ns()
        before=old.cell.ordinary.contact(*args)
        base=time.perf_counter_ns()
        core,detail=cell.contact(*args,way="base",method=method)
        end=time.perf_counter_ns()
        timer.append((base-start,end-base))
        slow,extra=cell.contact(*args,way="base",method=method,check=True)
        after,(signal,mode),(_,_,query),kept,prime,marks,gain=core
        assert torch.equal(after,before[0])and torch.equal(kept,slow[3])
        assert torch.equal(signal,slow[1][0])and all(torch.equal(v,extra[p])for p,v in detail.items())
        assert all(torch.equal(a,b)for a,b in zip(before[5],marks,strict=True))
        roots.append(fingerprint([memory,subject,after,kept,prime,gain]))
        if n<=k<n+3:
            steps.append((memory,query,signal,detail,marks))
            top=detail["focus"].topk(2,dim=1)
            details.append(dict(focus=top.indices[:,0].tolist(),old=(detail["focus"][:,0]*1.e5).round().long().tolist(),
                  gap=((top.values[:,0]-top.values[:,1])*1.e5).round().long().tolist(),
                  power=(detail["evidence"][:,0]*1.e5).round().long().tolist()))
        memory,subject=after,kept
    assert len(steps)==3
    return (deck,steps,roots),details


def pack(which,method,records,details):
    data={(x["way"],x["j"],x["word"]):x for x in records}
    assert len(data)==len(records)==576
    def bits(q):return sum(q[name]<<k for k,name in enumerate(("item","person","place","other","familiar")))
    result=[]
    for j in range(48):
        for t,w in enumerate(STEPS_TO_ASK):
            q=data["base",j,w]
            result.append(dict(dataset=which,method=method,panel=q["panel"],j=j,t=t,site=q["site"],intent=q["intent"],
                  depth=q["depth"],point=q["point"],alignment=q["alignment"],written=q["written"],
                  first=q["first"],**{k:v[j]for k,v in details[t].items()},
                  **{name:bits(data[name,j,w])for name in WAYS}))
    return result


@torch.no_grad()
def measure(home,i,phase):
    began=time.monotonic()
    guard(home,began)
    floor,gate,s,config,prior=parent(home,i)
    rev=phase=="repeat"
    results={}
    timing={}
    paths={}
    proofs={}
    for d in order(SETS,rev):
        for method in order(METHODS,rev):
            start=time.monotonic()
            probe=[]
            samples={name:series(floor,gate,s,name,d,method,probe)for name in order(PANELS,rev)}
            k=d+"_"+method
            paths[k]=[pin(samples[name][0][2])for name in PANELS]
            history={}
            for j in order(range(len(PANELS)),rev):
                name=PANELS[j]
                idx,extra=samples[name]
                donor=samples[PANELS[c.OFFSET[j]]][0]
                history[name]=old.evaluate(s,floor,name,idx,donor,rev)
                results[d,method,name]=pack(d,method,history[name],extra)
            full=[z for name in PANELS for z in history[name]]
            if d=="first"and method=="old":
                assert full==prior["rows"]and paths[k]==prior["states"]
            proofs[k]=pin(full)
            if d!="new"and method in ("both","old"):
                old_run,=[q for q in rows("timing","bynamer")if (q["seed"],q["dataset"],q["method"])==(i,d,method)]
                assert old_run["series"]==pin(paths[k])and old_run["answers"]==proofs[k]
            times=list(zip(*probe))
            timing[k]=dict(n=len(probe),original_ns=int(statistics.median(times[0])),
                           revised_ns=int(statistics.median(times[1])))
            print("GUESTWORD",i,d,method,proofs[k][:12],round(time.monotonic()-start,2),flush=True)
            guard(home,began)
    assert config["model"]==fingerprint(floor.state_dict())and config["topic"]==fingerprint(gate.state_dict())
    result=dict(config=config,scripts=scripts(),roots=paths,hashes=proofs,
                items=[q for d in SETS for m in METHODS for p in PANELS for q in results[d,m,p]])
    dest=path(home,i)
    if rev:assert result==read(dest/"exam.json")["result"]
    file=dest/(phase+".json")
    if file.exists():assert result==read(file)["result"]
    else:save(file,dict(result=result,digest=pin(result),timing=timing,seconds=time.monotonic()-began))


def grade(home):
    import guestword_counts as score
    table={k:[]for k in ("runs","timing","items")}
    for i in (1,2,3):
        _,_,_,config,_=parent(home,i)
        d=path(home,i)
        x,y=[read(d/(phase+".json"))for phase in ("exam","repeat")]
        r=x["result"]
        assert r==y["result"]and pin(r)==x["digest"]==y["digest"]
        assert r["config"]==config and r["scripts"]==scripts()
        table["runs"].append(dict(**config,exam=x["digest"],file=sha(d/"exam.json"),replay=sha(d/"repeat.json"),
               items=pin(r["items"]),ms=round(1.e3*x["seconds"]),reverse_ms=round(1.e3*y["seconds"])))
        for which in SETS:
            for method in METHODS:
                k=which+"_"+method
                table["timing"].append(dict(seed=i,dataset=which,method=method,
                      series=pin(r["roots"][k]),answers=r["hashes"][k],**x["timing"][k],
                      ordinary2=y["timing"][k]["original_ns"],revised2=y["timing"][k]["revised_ns"]))
        table["items"].extend(dict(seed=i,**r)for r in r["items"])
    table.update(score.totals(table))
    for k,seq in table.items():
        for j in range(0,len(seq),432):output(f"guestword_{k}_{j//432+1:03d}.csv",seq[j:j+432])
    score.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    home=Path(sys.argv[1])
    if sys.argv[2]=="grade":grade(home)
    else:
        assert sys.argv[2]in ("exam","repeat")
        for number in sys.argv[3:]:measure(home,int(number),sys.argv[2])
