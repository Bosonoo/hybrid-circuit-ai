"""WAYSTATION. Extract raw attempts, aggregate amplitudes and causal-load comparisons."""
from pathlib import Path
from statistics import median
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from waystation_counts import ARMS,TESTS,PAIRS,pack,pin,grade,total,verify,FIELDS
from waystation_run import read,sha,place,code,DECK
from report import output


def report(home):
    tab={k:[]for k in FIELDS}
    for i in (1,2,3):
        d=place(home,i)
        if not (d/"repeat.json").is_file():continue
        x,y=(read(d/(p+".json"))for p in ("exam","repeat"))
        z=x["proof"];cfg=z["cfg"]
        assert z==y["proof"]and pin(z)==x["stamp"]==y["stamp"]
        assert cfg["deck"]==DECK and cfg["files"]==code()and cfg["seed"]==i
        job=dict(items=[],steps=[],timings=[])
        for a in ARMS:
            times=x["timing"][a]+y["timing"][a]
            assert len(times)==len(TESTS)*4 and min(times)>0
            job["timings"].append(dict(seed=i,arm=a,menus=2*PAIRS,batches=len(times),median_us=round(median(times)),us=sum(times)))
        for s,length,k in TESTS:
            group=z["results"][f"{s}_{length}_{k}"]
            for a in ARMS:
                tag=dict(seed=i,style=s,depth=length,load=k,arm=a)
                q=group["read"][a]
                mark=pin(q)
                for j in range(PAIRS):
                    def values(key,n):
                        return [q[str(r)][key][m][g][n-1]for m in (j*2,j*2+1)for r in (0,1)for g in (0,1,2)]
                    job["items"].append(dict(**tag,j=j,bank=group["bank"],receipt=mark,
                         gold=pack(grade(s,length,k,j)),pick=pack(values("choices",6)),
                         four=pack(values("choices",4)),when=pack(values("times",6),7)))
                for t in range(length):
                    points=[(n,j)for n in range(2*PAIRS)for j in range(2)]
                    def get(arr,pos):return [arr[n][j][pos]for n,j in points]
                    def flag(arr,mask):return [int((arr[n][j]&mask)==mask)for n,j in points]
                    rec=q["audit"]
                    strength=get(rec["strength"],t);align=get(rec["cosine"],t)
                    live=flag(rec["power"],(2<<t)-1)
                    prev=flag(rec["power"],(1<<t)-1)
                    fit=flag(rec["fit"],1<<t)
                    direct=flag(group["individual"],1<<t)
                    all0=flag(group["individual"],(1<<length)-1)
                    job["steps"].append(dict(**tag,step=t+1,n=len(points),direct=sum(direct),all_direct=sum(all0),
                         alive=sum(live),lost=sum(prev)-sum(live),aligned=sum(fit),
                         reached=sum(x0*y0 for x0,y0 in zip(live,fit,strict=True)),
                         strength=round(median(strength)),cosine=round(median(align)),path=group["direct"]))
        tab["runs"].append(dict(seed=i,**z["source"],writer=cfg["writer"],code=pin(cfg["files"]),deck=DECK,
            exam=x["stamp"],repeat=sha(d/"repeat.json"),exam_ms=round(x["seconds"]*1000),
            repeat_ms=round(y["seconds"]*1000),**{name:pin(h)for name,h in job.items()}))
        for name,q in job.items():tab[name].extend(q)
    tab.update(total(**tab))
    for name,g in tab.items():
        for j in range(0,len(g),512):output(f"waystation_{name}_{j//512+1:03d}.csv",g[j:j+512])
    verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
