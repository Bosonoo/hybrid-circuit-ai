"""OFFPRINTWIDE. Verify the two replays. No private text, parameters or state released."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import offprintwide_counts as counts
from offprintwide_run import ARMS,compare,read,path,sha,pin
from report import output


def report(home):
    tables=dict(runs=[],items=[])
    for i in (1,2,3):
        for a in ARMS:
            folder=path(home,i,a)
            x,y=[read(folder/(k+".json"))for k in ("exam","repeat")]
            q=x["proof"]
            assert q["arm"]==a and q["seed"]==i
            items,gap=compare(x,y)
            tables["runs"].append(dict(seed=i,arm=a,exam=x["stamp"],replay=y["stamp"],receipt=sha(folder/"repeat.json"),
                 source=q["source"],deck=q["deck"],code=pin(q["scripts"]),gap=round(gap*1.e10),
                 elapsed_ms=round(x["seconds"]*1000),reverse_ms=round(y["seconds"]*1000),items=pin(items)))
            tables["items"].extend(items)
    tables.update(counts.total(**tables))
    for k,values in tables.items():
        for j in range(0,len(values),384):output(f"offprintwide_{k}_{j//384+1:03d}.csv",values[j:j+384])
    counts.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
