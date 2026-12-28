"""Verify paired FOLLOWSPOT receipts before exporting numeric rows and digests."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from followspot_probe import (read,sha,pin,path,original,previous,scripts,pick,c,DECK)
from followspot_counts import total,verify,MODES,SIZES
from report import output


def collect(home):
    assert pick.MODES==MODES and pick.SIZES==SIZES
    runs=[];items=[]
    for i in range(1,4):
        d=path(home,i)
        if not (d/"repeat.json").is_file():continue
        cases=c.cases(c.Lexicon(home,i))
        old=original(home,i,"contrast")
        prev=previous(home,i,old)
        x,y=[read(d/f"{k}.json")for k in ("exam","repeat")]
        p=x["proof"]
        assert p==y["proof"]and pin(p)==x["digest"]==y["digest"]
        assert (p["seed"],p["files"],p["deck"])==(i,scripts(),DECK)==(i,p["files"],pin(cases))
        assert p["old"]==pin(old)and p["reader"]==pick.reader(home,i)[1]
        for q in p["items"]:
            ex=cases[q["j"]*7+q["pair"]]
            assert pin(ex)==q["case"]and pin(ex["prefix"])==q["given"]
            assert ex["choices"][::1 if not q["side"]else -1]==[q["yes"],q["no"]]
            if q["method"]=="native":
                t=prev[q["j"],q["pair"],q["side"],q["level"]]
                assert all(t[k]==q[k]for k in t if k not in ("arm","method","internal"))
        runs.append(dict(seed=i,model=p["model"],scripts=pin(scripts()),reader=p["reader"]["model"],
             prior=p["old"],filter_fit=p["reader"]["last"],filter_exam=p["reader"]["exam"],
             ticks=p["ticks"],exam=x["digest"],replay=sha(d/"repeat.json"),items=pin(p["items"]),deck=DECK,
             ms=round(x["seconds"]*1000),reverse=round(y["seconds"]*1000),
             peak=max(x["peak"],y["peak"]),warm=max(x["warm"],y["warm"])))
        items.extend(p["items"])
    for k,v in dict(runs=runs,items=items,**total(runs,items)).items():
        for j in range(0,len(v),384):
            output(f"followspot_{k}_{j//384+1:03d}.csv",v[j:j+384])
    verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    collect(Path(sys.argv[1]))
