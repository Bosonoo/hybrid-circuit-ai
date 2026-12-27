"""PINSTRIPE. Matched visible requests and pre-scoring checks over all three courses."""
from pathlib import Path
import sys,time,statistics
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pinstripe_fit as fit
import lengthwise_fit as matched
import nameplate_fit as trained
from lengthwise_measure import series
from pinstripe_fit import prior,c,read,save,pin,fingerprint,sha,torch,DECK
from pinstripe_cases import SETS,PANELS,STEPS,ARMS
from guestword_run import old,cell,order,rows,output


def scripts():
    return {**matched.files(),**trained.scripts(),**fit.files(),**{n:sha(Path(__file__).with_name(n+".py"))
         for n in ("pinstripe_measure","lengthwise_measure")}}


def load(home,i,a,base,original):
    opening=a.split("_")[0]
    select=a.endswith("_vary")
    gate=original
    gatefit="frozen"
    point="frozen"
    if select:
        gate,trained_item=trained.load(home,i,"vary")
        src,=[q for q in rows("runs","nameplate")if (q["seed"],q["arm"])==(i,"vary")]
        ref=trained.path(home,i,"vary")
        assert sha(ref/"repeat.json")==src["replay"]and sha(ref/"fit.json")==src["fit"]
        assert trained_item["mark"]["file"]==src["final"]and fingerprint(gate.state_dict())==src["controller"]
        gatefit=src["exam"]
        point=src["fit"]
    floor=base
    end=None
    initial="frozen"
    if opening!="original":
        source=fit if opening=="blend"else matched
        floor,_,end=source.load(home,i,opening,base)
        basepath=source.path(home,i,opening)
        initial=sha(basepath/"fit.json")
        if opening!="blend":
            row,=[q for q in rows("runs","lengthwise")if (q["seed"],q["arm"])==(i,opening)]
            assert row["replay"]==sha(basepath/"repeat.json")and row["fit"]==initial
            assert row["active"]==fingerprint(floor.state_dict())and row["final"]==end["mark"]["file"]
    return floor,gate,end,dict(arm=a,controller=fingerprint(gate.state_dict()),active=fingerprint(floor.state_dict()),
                 latest=DECK,program=pin(scripts()),source_gate=gatefit,gate_fit=point,fit=initial,
                 course=end["cfg"]["text"]if end else "frozen",final=end["mark"]["file"]if end else "frozen")


@torch.no_grad()
def measure(home,i,a,phase):
    began=time.monotonic()
    fit.guard(home,began)
    base,old_gate,s,config=fit.parent(home,i)
    floor,gate,_,facts=load(home,i,a,base,old_gate)
    rev=phase=="repeat"
    dest=fit.path(home,i,a)
    dest.mkdir(parents=True,exist_ok=True)
    file=dest/(phase+".json")
    cfg=dict(**config,**facts)
    assert (cfg["active"]==cfg["model"])==(a=="original_vary")
    assert (cfg["controller"]==cfg["topic"])==(a=="blend")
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
        if d in c.guest.SETS and a=="original_vary":
            saved,=[q for q in rows("timing","nameplate")if (q["seed"],q["dataset"],q["arm"])==(i,d,"vary")]
            assert saved["series"]==pin(paths[d])and saved["answers"]==proofs[d]
        times=list(zip(*probe))
        timing[d]=dict(n=len(probe),ns=int(statistics.median(times[1])))
        fit.guard(home,began)
    assert cfg["controller"]==fingerprint(gate.state_dict())and cfg["active"]==fingerprint(floor.state_dict())
    result=dict(config=cfg,scripts=scripts(),roots=paths,hashes=proofs,
                items=[q for d in SETS for p in PANELS for q in results[d,p]])
    if rev:assert result==previous()
    save(file,dict(result=result,digest=pin(result),timing=timing,seconds=time.monotonic()-began))
    fit.guard(home,began)
    print("PINSTRIPE",i,a,phase,pin(result)[:12],round(time.monotonic()-began,1),flush=True)


def report(home):
    import pinstripe_counts as count
    table={k:[]for k in count.RAW}
    for i in (1,2,3):
        base,old_gate,_,meta=fit.parent(home,i)
        for a in ARMS:
            d=fit.path(home,i,a)
            floor,gate,end,parts=load(home,i,a,base,old_gate)
            x,y=[read(d/(stage+".json"))for stage in ("exam","repeat")]
            r=x["result"]
            assert r==y["result"]and pin(r)==x["digest"]==y["digest"]
            cfg=r["config"]
            assert all(cfg[k]==v for k,v in meta.items())and cfg["arm"]==a and cfg["latest"]==DECK
            assert r["scripts"]==scripts()and cfg["program"]==pin(scripts())
            assert fingerprint(floor.state_dict())==cfg["active"]
            assert cfg==dict(**meta,**parts)
            if a=="blend":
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
        for j in range(0,len(seq),384):output(f"pinstripe_{k}_{j//384+1:03d}.csv",seq[j:j+384])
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
