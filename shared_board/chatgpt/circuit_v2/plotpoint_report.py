"""PLOTPOINT. Replay free connected visits and check shared unmodified contacts."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import ballotbox_live as live
import plotpoint_read as run
import plotpoint_counts as count
from switchplate_live_report import pin,read,sha,Lexicon,annotate,material,output,deck,LIMIT,DECK,recount


from sparekey_live_report import challenge


def command(i,a,z,lex,ref):
    for row in recount(i,a,z,lex):
        b,n=divmod(row["j"],12)
        x,y=[u["data"][str(b)]["cases"][row["panel"]]for u in (ref,z)]
        s,r=x["output"],y["output"]
        for name in ("mass","location","read","hold","lexical","choice"):
            assert r[name]==s[name],(i,a,b,row["panel"],name)
        same=int(x["initial"]==y["initial"])
        yield dict(**row,same=same,command=s["choice"][n],now=r["choice"][n],
                   first=s["routes"][n][0],next_first=r["routes"][n][0],
                   old_signals=int(r["lexical"][n]==s["lexical"][n]))


def report(h,reader=run,prefix=count.PREFIX):
    table=dict(runs=[],items=[],prior=[],orders=[])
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
            ref=reader.confirm(h,i,a)
            assert pin(ref)==z["model"]["control"]
            items=list(command(i,a,z,lex,ref))
            prior=list(annotate(z["earlier"],i,a,lex,LIMIT))
            orders=list(challenge(i,a,z,lex))
            table["orders"].extend(orders)
            table["runs"].append(dict(orders=pin(orders),seed=i,arm=a,deck=DECK,**z["model"],scripts=pin(z["code"]),
                items=pin(items),earlier=pin(prior),steps=z["steps"],exam=x["stamp"],repeat=sha(path/"repeat.json"),
                exam_ms=round(1000*x["seconds"]),repeat_ms=round(1000*y["seconds"]),
                temp=max(x["temp"],y["temp"]),peak=max(x["peak"],y["peak"])))
            table["items"].extend(items)
            table["prior"].extend(prior)
    table.update(count.total(**table))
    for name,data in table.items():
        for at in range(0,len(data),432):
            output(f"{prefix}_{name}_{at//432+1:03d}.csv",data[at:at+432])
    count.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
