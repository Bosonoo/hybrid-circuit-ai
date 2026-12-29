"""BACKLOT. Expose the complete update and verification record with each comparison."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import backlot_train as fit
from backlot_train import pin,read,sha,ARMS,STEPS
from report import output
from loom_counts import rows


def log(h,i,a,b,end):
    cfg=end["cfg"]
    d=fit.compact.place(h,i,"full",b)if a=="compact"else fit.place(h,i,b)
    pilot=read(d/"pre.json")
    assert cfg==pilot["cfg"]and end["mark"]["file"]==sha(d/"step640.pt")
    run=[]
    for row in end["tape"]:
        run.append(dict(seed=i,arm=a,cycle=b,**{k:row[k]for k in ("j","ticks","live","pieces","marked",
            "prompt","precise","source","lesson","aligned","plain","written","rehearsal","retained")},loss=round(row["cost"]*1.e6),grad=round(row["grad"]*1.e6),
            return_grad=round(row["return_grad"]*1.e9),return_norm=round(row["return_norm"]*1.e9),
            earliest=round(row["earliest"]*1.e9),weakest=round(row["weakest"]*1.e9),
            added=round(row["additional"]*1.e9),ordinary=row["ordinary"],joint=row["joint"],gradient=row.get("gradients","none"),
            terms=pin(row["terms"]),sample=pin(row["samples"]),weights=row.get("model","none"),
            optim=row.get("optim","none"),probe=int("different"in row),changed=row.get("different",0),
            routes=row.get("source_delta",0),diff=round(row.get("delta",0.)*1.e6)))
    total=lambda k:sum(u[k]for u in run)
    assert len(run)==STEPS==640 and all(x["j"]==j for j,x in enumerate(run,1))
    assert all(run[j-1]["gradient"]!="none"and run[j-1]["weights"]!="none"
               and run[j-1]["optim"]!="none"for j in ([1,100,110,640]if b==1 else [*range(1,11),640]))
    return dict(seed=i,arm=a,cycle=b,first=(b-1)*STEPS+1,last=b*STEPS,total=cfg["total"],
            adjust=cfg["adjust"],rate=pin(cfg["rates"]),anchor=cfg["anchor"],course=cfg["course"],
            settings=pin(cfg),start=cfg["first"],model=end["mark"]["model"],final=end["mark"]["file"],
            resume=pilot["mark"]["file"]if b==1 else cfg["previous"],
            pre_ms=round(pilot["total"]*1000),fit_ms=round(end["total"]*1000),
            peak=max(pilot["peak"],end["peak"]),temp=max(pilot["warm"],end["warm"]),
            replay=end["repeat"],trace=pin(run),ticks=total("ticks"),live=total("live"),pieces=total("pieces"),
            ordinary=total("ordinary"),model_correct=total("prompt"),critical=total("precise"),
            written=total("written"),kept=total("retained"),lessons=total("lesson"),loss=total("loss")),run


def emit(h):
    cached=[];tapes=[]
    for i in (1,2,3):
        if not (h/fit.ROOT/str(i)/"4"/"fit.json").exists():continue
        old={}
        for b in (1,2,3,4):
            ref=fit.compact.snapshot(h,i,"full",b)
            new=fit.snapshot(h,i,b)
            fit.exposure(i,ref,new)
            pair=[]
            for a,x in zip(ARMS,(ref,new),strict=True):
                y,series=log(h,i,a,b,x)
                if b>1:
                    assert y["start"]==old[a]["model"]and y["resume"]==old[a]["final"]
                    assert y["course"]==old[a]["course"]
                old[a]=y
                pair.append(y)
                cached.append(y)
                tapes.extend(series)
                print("BACKLOT",i,a,b,y["model_correct"],y["pieces"],y["written"],y["fit_ms"],flush=True)
            assert all(pair[0][k]==pair[1][k]for k in ("ticks","live","pieces","ordinary","adjust","rate","anchor"))
    assert cached
    for key,table in (("fits",cached),("steps",tapes)):
        n=48 if key=="fits"else 320
        for j in range(0,len(table),n):output(f"backlot_{key}_{j//n+1:03d}.csv",table[j:j+n])
        assert table==list(rows(key,"backlot"))


if __name__=="__main__":emit(Path(sys.argv[1]))
