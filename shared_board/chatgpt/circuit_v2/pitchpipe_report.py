"""PITCHPIPE. Check underlying visits and role preferences with and without THREADER's bias."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pitchpipe_run as live
import pitchpipe_counts as count
from switchplate_live_report import pin,read,sha,Lexicon,annotate,material,output,deck,LIMIT,DECK,recount


def command(i,a,z,lex,ref):
    for row in recount(i,a,z,lex):
        b,n=divmod(row["j"],12)
        x,y=[u["data"][str(b)]["cases"][row["panel"]]for u in (ref,z)]
        s,r=x["output"],y["output"]
        for name in ("signals","input","bank","score","mass","choice","location","force","lexical",
                     "rowquery","rowsubject","subject","trace_word","borrow","read","hold","drive"):
            assert r[name]==s[name],(i,a,b,row["panel"],name)
        same=int(x["initial"]==y["initial"])
        if same:
            for name in ("marker",):assert s[name]==r[name]
            assert s["tape"]["start"]==r["tape"]["start"]
        yield dict(**row,same=same,command=s["choice"][n],first=s["routes"][n][0],
                   next_first=r["routes"][n][0],before_first=s["tape"]["ids"][n][0],
                   after_first=r["tape"]["ids"][n][0])


def report(h,reader=live,prefix="pitchpipe"):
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
            ref=live.confirm(h,i,a)
            assert pin(ref)==z["model"]["control"]
            items=list(command(i,a,z,lex,ref))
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
