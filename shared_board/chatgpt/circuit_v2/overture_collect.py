"""OVERTURE. Verify both private passes. Export scoring contacts and hashes only."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from overture_probe import c,path,scripts,read,sha,DECK,original,ARMS,pin
from overture_margin import totals,verify
from report import output


def collect(home):
    runs=[]
    tests=[]
    for i in (1,2,3):
        if not all((path(home,i,a)/"repeat.json").is_file()for a in ARMS):continue
        cases=c.cases(c.Lexicon(home,i))
        assert pin(cases)==DECK
        for a in ARMS:
            d=path(home,i,a)
            x,y=[read(d/(k+".json"))for k in ("exam","repeat")]
            p=x["proof"]
            assert p==y["proof"]and pin(p)==x["digest"]==y["digest"]
            assert (p["seed"],p["arm"],p["files"],p["deck"])==(i,a,scripts(),DECK)
            assert p["exam"]==pin(original(home,i,a))
            items=p["items"]
            for q in items:
                ex=cases[q["j"]*7+q["pair"]]
                assert pin(ex)==q["case"]and pin(ex["prefix"])==q["given"]
                assert ex["choices"][::1 if not q["side"]else -1]==[q["yes"],q["no"]]
            runs.append(dict(seed=i,arm=a,program=pin(scripts()),model=p["model"],prior=p["exam"],events=p["events"],
                     ticks=p["ticks"],exam=x["digest"],replay=sha(d/"repeat.json"),items=pin(items),deck=DECK,
                     ms=round(x["seconds"]*1000),reverse=round(y["seconds"]*1000),
                     peak=max(x["peak"],y["peak"]),warm=max(x["warm"],y["warm"])))
            tests.extend(items)
    export=dict(runs=runs,items=tests,**totals(runs,tests))
    for k,v in export.items():
        for j in range(0,len(v),384):
            output(f"overtureprobe_{k}_{j//384+1:03d}.csv",v[j:j+384])
    verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    collect(Path(sys.argv[1]))
