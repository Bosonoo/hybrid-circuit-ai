"""WORKORDER. Common interpretation of the independent author and later answer."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import workorder_read as live
import workorder_counts as count
from foundry_report import pin,read,sha,Lexicon,annotate,output,deck,LIMIT,DECK
from switchplate_live_report import recount


def report(h,reader=live,prefix="workorder"):
    table=dict(runs=[],items=[],prior=[])
    for i in (1,2,3):
        if not all((reader.place(h,i,a)/"repeat.json").exists()for a in reader.ALL):continue
        lex=Lexicon(h,i)
        for a in reader.ALL:
            path=reader.place(h,i,a)
            x,y=[read(path/(v+".json"))for v in ("exam","repeat")]
            z=x["proof"]
            assert z==y["proof"]and x["stamp"]==y["stamp"]==pin(z)
            assert (z["seed"],z["arm"],z["deck"],z["limit"])==(i,a,DECK,LIMIT)
            assert z["code"]==reader.code()
            items=list(recount(i,a,z,lex))
            prior=list(annotate(z["earlier"],i,a,lex,LIMIT))
            table["runs"].append(dict(seed=i,arm=a,deck=DECK,**z["model"],scripts=pin(z["code"]),
                items=pin(items),earlier=pin(prior),steps=z["steps"],exam=x["stamp"],repeat=sha(path/"repeat.json"),
                exam_ms=round(1000*x["seconds"]),repeat_ms=round(1000*y["seconds"]),
                temp=max(x["temp"],y["temp"]),peak=max(x["peak"],y["peak"])))
            table["items"].extend(items)
            table["prior"].extend(prior)
    table.update(count.total(**table))
    for name,data in table.items():
        for at in range(0,len(data),432):
            output(f"{prefix}_{name}_{at//432+1:03d}.csv",data[at:at+432])
    count.verify(prefix)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
