"""CORKBOARD. Export aggregate evidence by case after independent replay."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import corkboard_counts as grade
from corkboard_run import files,origin,output,read,sha,pin,path,PIN,ARMS,FIT


def collect(home,i,a,c):
    base,prior=origin(home,i,a,c)
    d=path(home,i,a,c)
    x,y=[read(d/(k+".json"))for k in ("exam","repeat")]
    proof=x["proof"]
    assert proof==y["proof"]and pin(proof)==x["mark"]==y["mark"]
    assert proof["base"]==base["result"]and proof["version"]==files()and proof["deck"]==PIN==grade.PIN
    assert proof["model"]==base["model"]
    tag=dict(seed=i,arm=a,course=c)
    assert all(proof[k]==v for k,v in tag.items())
    group=[]
    for depth in map(str,range(1,5)):
        trials=proof["trials"][depth]
        assert len(trials)==16*24*3
        for start in range(0,len(trials),3):
            t=trials[start:start+3]
            h=t[0]
            assert all(r["mask"]==h["mask"]for r in t)
            group.append(grade.pack(tag,h["mask"],h["j"],int(depth),t))
    return dict(**tag,source=proof["base"],model=proof["model"],exam=x["mark"],
                repeat=sha(d/"repeat.json"),items=pin(group),deck=PIN,version=pin(files()),
                exam_ms=round(x["seconds"]*1000),repeat_ms=round(y["seconds"]*1000)),group


def main(home):
    runs=[]
    items=[]
    for i in grade.SEEDS:
        for a in ARMS:
            for c in FIT:
                if not (path(home,i,a,c)/"repeat.json").exists():continue
                run,group=collect(home,i,a,c)
                runs.append(run)
                items+=group
    tables=dict(runs=runs,items=items,**grade.total(runs,items))
    for k,v in tables.items():
        for j in range(0,len(v),480):output(f"corkboard_{k}_{j//480+1:03d}.csv",v[j:j+480])
    grade.verify()


if __name__=="__main__":main(Path(sys.argv[1]))
