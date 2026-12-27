"""LENGTHWISE. Matched visible requests and pre-scoring checks over all three courses."""
from pathlib import Path
import sys,time,statistics
sys.path.insert(0,str(Path(__file__).resolve().parent))
import lengthwise_fit as fit
from lengthwise_fit import prior,c,read,save,pin,fingerprint,sha,torch,DECK
from lengthwise_cases import SETS,PANELS,STEPS,ARMS
from guestword_run import old,cell,order,rows,output


def scripts():
    return {**fit.files(),"lengthwise_measure":sha(Path(__file__))}


def load(home,i,a,base):
    if a=="frozen":return base,None
    updated,_,report=fit.load(home,i,a,base)
    return updated,report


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



@torch.no_grad()
def measure(home,i,a,phase):
    began=time.monotonic()
    fit.guard(home,began)
    base,gate,s,config=fit.parent(home,i)
    floor,sheet=load(home,i,a,base)
    rev=phase=="repeat"
    dest=fit.path(home,i,a)
    dest.mkdir(parents=True,exist_ok=True)
    file=dest/(phase+".json")
    cfg=dict(**config,arm=a,active=fingerprint(floor.state_dict()),latest=DECK,program=pin(scripts()))
    assert (cfg["active"]==cfg["model"])==(a=="frozen")
    if sheet is not None:
        cfg.update(course=sheet["cfg"]["text"],fit=sha(dest/"fit.json"),final=sheet["mark"]["file"])
    else:
        cfg.update(course="frozen",fit="frozen",final="frozen")
    def previous():return read(dest/"exam.json")["result"]
    if file.exists():
        pilot=read(file)
        assert pilot["digest"]==pin(pilot["result"])and pilot["result"]["config"]==cfg and pilot["result"]==previous()
        return
    method="invite"
    results={}
    timing={}
    paths={}
    proofs={}
    for d in order(SETS,rev):
        probe=[]
        samples={name:series(floor,gate,s,name,d,method,probe)for name in order(PANELS,rev)}
        paths[d]=[pin(samples[name][0][2])for name in PANELS]
        history={}
        for j in order(range(len(PANELS)),rev):
            name=PANELS[j]
            idx,extra=samples[name]
            donor=samples[PANELS[c.guest.OFFSET[j]]][0]
            history[name]=old.evaluate(s,floor,name,idx,donor,rev)
            results[d,name]=prior.pack(d,method,history[name],extra)
        proofs[d]=pin([z for name in PANELS for z in history[name]])
        if d in c.guest.SETS and a=="frozen":
            saved,=[q for q in rows("timing","guestword")if (q["seed"],q["dataset"],q["method"])==(i,d,method)]
            assert saved["series"]==pin(paths[d])and saved["answers"]==proofs[d]
        times=list(zip(*probe))
        timing[d]=dict(n=len(probe),ns=int(statistics.median(times[1])))
        fit.guard(home,began)
    assert cfg["topic"]==fingerprint(gate.state_dict())and cfg["active"]==fingerprint(floor.state_dict())
    result=dict(config=cfg,scripts=scripts(),roots=paths,hashes=proofs,
                items=[q for d in SETS for p in PANELS for q in results[d,p]])
    if rev:assert result==previous()
    save(file,dict(result=result,digest=pin(result),timing=timing,seconds=time.monotonic()-began))
    fit.guard(home,began)
    print("LENGTHWISE",i,a,phase,pin(result)[:12],round(time.monotonic()-began,1),flush=True)


def report(home):
    import lengthwise_counts as count
    table={k:[]for k in count.RAW}
    for i in (1,2,3):
        base,_,_,meta=fit.parent(home,i)
        for a in ARMS:
            d=fit.path(home,i,a)
            floor,end=load(home,i,a,base)
            x,y=[read(d/(stage+".json"))for stage in ("exam","repeat")]
            r=x["result"]
            assert r==y["result"]and pin(r)==x["digest"]==y["digest"]
            cfg=r["config"]
            assert all(cfg[k]==v for k,v in meta.items())and cfg["arm"]==a and cfg["latest"]==DECK
            assert r["scripts"]==scripts()and cfg["program"]==pin(scripts())
            assert fingerprint(floor.state_dict())==cfg["active"]
            if end is not None:
                assert cfg["fit"]==sha(d/"fit.json")and cfg["final"]==end["mark"]["file"]
                reg=end["cfg"]
                assert cfg["course"]==reg["text"]
                steps=[dict(seed=i,arm=a,j=row["j"],n=row["n"],batch=row["batch"],
                     **{k:round(row[k]*1.e9)for k in ("loss","direct","idle","drift","grad")},
                     model=row.get("model","skip"),opt=row.get("optimizer","skip"))for row in end["log"]]
                table["steps"].extend(steps)
                live,padded=fit.BUDGET[i-1]
                table["fits"].append(dict(seed=i,arm=a,practice=reg["text"],first=reg["floor"],held=reg["fixed"],
                      learned=cfg["active"],total=reg["trained"],cfg=pin(reg),live=live,padded=padded,trace=pin(steps),
                      path=cfg["final"],replay=end["replay"],ms=round(1.e3*end["seconds"])))
            items=[dict(seed=i,arm=a,**q)for q in r["items"]]
            table["runs"].append(dict(**cfg,exam=x["digest"],file=sha(d/"exam.json"),replay=sha(d/"repeat.json"),
                     items=pin(items),ms=round(1.e3*x["seconds"]),reverse_ms=round(1.e3*y["seconds"])))
            for dataset in SETS:
                table["timing"].append(dict(seed=i,arm=a,dataset=dataset,
                  series=pin(r["roots"][dataset]),answers=r["hashes"][dataset],**x["timing"][dataset],
                  again=y["timing"][dataset]["ns"]))
            table["items"].extend(items)
    table.update(count.totals(table))
    for k,seq in table.items():
        for j in range(0,len(seq),384):output(f"lengthwise_{k}_{j//384+1:03d}.csv",seq[j:j+384])
    count.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    home=Path(sys.argv[1])
    if sys.argv[2]=="grade":report(home)
    else:
        assert sys.argv[2]in ("exam","repeat")
        for arg in sys.argv[3:]:
            for a in order(ARMS,sys.argv[2]=="repeat"):
                measure(home,int(arg),a,sys.argv[2])
