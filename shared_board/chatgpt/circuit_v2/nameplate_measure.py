"""NAMEPLATE. Matched visible requests and pre-scoring checks over all three courses."""
from pathlib import Path
import sys,time,statistics
sys.path.insert(0,str(Path(__file__).resolve().parent))
import nameplate_fit as fit
from nameplate_fit import prior,c,read,save,pin,fingerprint,sha,torch,ARMS,STEPS,DECK
from nameplate_cases import SETS,PANELS
from guestword_run import old,cell,order,rows,output


def scripts():
    return {**fit.scripts(),"nameplate_measure":sha(Path(__file__))}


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
    fit.check(home,began)
    floor,base,s,config=fit.parent(home,i)
    gate,sheet=fit.load(home,i,a)
    rev=phase=="repeat"
    dest=fit.path(home,i,a)
    dest.mkdir(parents=True,exist_ok=True)
    file=dest/(phase+".json")
    cfg=dict(**config,arm=a,controller=fingerprint(gate.state_dict()),latest=DECK,program=pin(scripts()))
    assert (cfg["controller"]==cfg["topic"])==(a=="frozen")
    if sheet is not None:
        cfg.update(course=sheet["cfg"]["lesson"],fit=sha(dest/"fit.json"),final=sheet["mark"]["file"])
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
            donor=samples[PANELS[c.c.OFFSET[j]]][0]
            history[name]=old.evaluate(s,floor,name,idx,donor,rev)
            results[d,name]=prior.pack(d,method,history[name],extra)
        proofs[d]=pin([z for name in PANELS for z in history[name]])
        if d!="again"and a=="frozen":
            saved,=[q for q in rows("timing","guestword")if (q["seed"],q["dataset"],q["method"])==(i,d,method)]
            assert saved["series"]==pin(paths[d])and saved["answers"]==proofs[d]
        times=list(zip(*probe))
        timing[d]=dict(n=len(probe),ns=int(statistics.median(times[1])))
        fit.check(home,began)
    assert cfg["model"]==fingerprint(floor.state_dict())and cfg["controller"]==fingerprint(gate.state_dict())
    result=dict(config=cfg,scripts=scripts(),roots=paths,hashes=proofs,
                items=[q for d in SETS for p in PANELS for q in results[d,p]])
    if rev:assert result==previous()
    save(file,dict(result=result,digest=pin(result),timing=timing,seconds=time.monotonic()-began))
    fit.check(home,began)
    print("NAMEPLATE",i,a,phase,pin(result)[:12],round(time.monotonic()-began,1),flush=True)


def report(home):
    import nameplate_counts as count
    table={k:[]for k in count.RAW}
    for i in (1,2,3):
        _,_,_,meta=fit.parent(home,i)
        for a in ARMS:
            d=fit.path(home,i,a)
            gate,end=fit.load(home,i,a)
            x,y=[read(d/(stage+".json"))for stage in ("exam","repeat")]
            r=x["result"]
            assert r==y["result"]and pin(r)==x["digest"]==y["digest"]
            cfg=r["config"]
            assert all(cfg[k]==v for k,v in meta.items())and cfg["arm"]==a and cfg["latest"]==DECK
            assert r["scripts"]==scripts()and cfg["program"]==pin(scripts())
            assert fingerprint(gate.state_dict())==cfg["controller"]
            if end is not None:
                assert cfg["fit"]==sha(d/"fit.json")and cfg["final"]==end["mark"]["file"]
                reg=end["cfg"]
                assert cfg["course"]==reg["lesson"]
                steps=[dict(i=i,arm=a,index=row["index"],j=row["j"],ok=row["ok"],seen=row["seen"],
                     padded=row["padded"],addresses=row["addresses"],active=row["active"],
                     loss=round(row["loss"]*1.e9),norm=round(row["norm"]*1.e9),
                     model=row.get("model","skip"),opt=row.get("optimizer","skip"))for row in end["rows"]]
                table["steps"].extend(steps)
                table["fits"].append(dict(seed=i,arm=a,practice=reg["lesson"],first=reg["first"],order=reg["order"],
                      learned=cfg["controller"],total=reg["total"],cfg=pin(reg),exposure=reg["packet"],trace=pin(steps),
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
        for j in range(0,len(seq),384):output(f"nameplate_{k}_{j//384+1:03d}.csv",seq[j:j+384])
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
