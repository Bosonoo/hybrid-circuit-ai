"""Local recoding of fixed repeated public synthetic tests, with raw texts outside Git."""
from pathlib import Path
import sys,shutil,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from practice_reader_data import dataset
from leitmotif import assess,pin,PANELS,samples,source
from leitmotif_counts import BITS,rows,total,verify
from report import output


def audit(h,i,end):
    t0=time.monotonic()
    def guard():
        assert time.monotonic()-t0<900 and shutil.disk_usage(h).free>17*2**30
    guard()
    frozen=dataset(h,i,end)
    book=frozen["models"]
    tasks=frozen["world"]
    early={(r["arm"],r["cycle"],r["panel"],r["j"]):r for r in rows("visits","repertory")if r["seed"]==i}
    lessons=[pin(samples(v))for v in (i,i%3+1)]
    def visit(b,a,p,j):
        x=tasks[p][j]
        rec=book[a+str(b)]["rows"][p][j]
        raw=early[a,b,p,j]
        assert raw["prompt"]==pin(x)and raw["literal"]==rec["literal"]and raw["follow"]==rec["follow"]
        return dict(seed=i,arm=a,cycle=b,panel=p,j=j,prompt=pin(x),receipt=raw["response"],
                    literal=rec["literal"],follow=rec["follow"],eligible=raw["eligible"],complete=rec["whole"],
                    **dict(zip(BITS,map(int,rec["review"]),strict=True)),**assess(i,rec,x))
    metrics=[];runs=[]
    for b in range(1,end+1):
        for a in ("last","full"):
            seq=[(p,j)for p in PANELS for j in range(24)]
            first=[visit(b,a,*key)for key in seq]
            assert first==[visit(b,a,*key)for key in reversed(seq)][::-1]
            metrics.extend(first)
            runs.append(dict(seed=i,arm=a,cycle=b,exam=book[a+str(b)]["exam"],own=lessons[0],other=lessons[1],
                         samples=len(samples(i)),unique=len({v[0]for v in samples(i)}),cases=pin(first)))
            guard()
    prior=[];kept=[]
    if (Path(__file__).resolve().parent/"metrics"/"leitmotif_runs_001.csv").exists():
        prior=list(rows("runs","leitmotif"))
        kept=list(rows("cases","leitmotif"))
        assert [x for x in prior if x["seed"]==i]==runs[:sum(x["seed"]==i for x in prior)]
        assert [x for x in kept if x["seed"]==i]==metrics[:sum(x["seed"]==i for x in kept)]
    def joined(old,new):
        return sorted([x for x in old if x["seed"]!=i]+new,key=lambda r:r["seed"])
    runs=joined(prior,runs);metrics=joined(kept,metrics)
    table=dict(runs=runs,cases=metrics,**total(runs,metrics))
    assert sum(len(str(x))for v in table.values()for x in v)<200*2**20
    for k,v in table.items():
        for j in range(0,len(v),768):output(f"leitmotif_{k}_{j//768+1:03d}.csv",v[j:j+768])
        assert list(rows(k,"leitmotif"))==v,k
    guard()
    verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    audit(Path(sys.argv[1]),int(sys.argv[2]),int(sys.argv[3]))
