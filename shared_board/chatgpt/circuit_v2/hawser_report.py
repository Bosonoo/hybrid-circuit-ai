"""HAWSER. Preserve free outcomes separately from anonymous grades."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import hawser_run as run
import hawser_counts as counts
from hawser_run import PAIRS,CROSS,pin,read,sha,deck
from cargolive_report import packet,Lexicon,judge,output
from loom_counts import rows


def items(i,z,ref,lex):
    archived={(v["panel"],v["j"]):v for v in rows("items","cargolive")
              if v["seed"]==i and v["arm"]=="register"}
    for r,p in PAIRS:
        for a,(b,m)in CROSS.items():
            for j in range(48,96):
                block,n=divmod(j,12)
                donor=(p,r)[b]
                prior=ref["data"][str(block)]
                record=z["data"][str(block)][r][a]
                output=record["output"]
                prev=[packet(x,n,lex)for x in prior[donor]["prefix"]]
                t=deck()[j]
                this=packet(output,n,lex)
                later=packet(record["follow"],n,lex)
                v=judge(this,later,prev,(*t[:-1],{"act":run.visit(t,donor)[0]}),"act")
                v["panel"]=donor
                old=archived[donor,j]
                if b==m:assert all(old[k]==w for k,w in v.items())
                v["panel"]=r
                same=int(run.visit(t,r)[0]==run.visit(t,p)[0])
                yield dict(seed=i,arm=a,j=j,**v,same=same,internal=archived[(p,r)[m],j]["internal"],
                      received=pin(output["lexical"][n]),body=output["tape"]["start"],state=record["saved"],
                      writer=b,access=m)


def report(h):
    table=dict(runs=[],items=[])
    for i in (1,2,3):
        d=run.place(h,i)
        if not (d/"repeat.json").is_file():continue
        x,y=[read(d/(a+".json"))for a in ("exam","repeat")]
        z=x["proof"]
        cfg=z["cfg"]
        assert z==y["proof"]and pin(z)==x["stamp"]==y["stamp"]
        ref=run.source(h,i)
        assert cfg["model"]==ref["cfg"]["model"]and cfg["code"]==run.code()
        assert cfg["seed"]==i and cfg["parent"]==pin(ref)
        data=list(items(i,z,ref,Lexicon(h,i)))
        table["items"].extend(data)
        table["runs"].append(dict(seed=i,exam=x["stamp"],repeat=sha(d/"repeat.json"),
            model=cfg["model"],parent=cfg["parent"],scripts=pin(cfg["code"]),ticks=z["ticks"],items=pin(data),
            peak=max(x["peak"],y["peak"]),temp=max(x["temp"],y["temp"]),
            exam_ms=round(x["seconds"]*1000),repeat_ms=round(y["seconds"]*1000)))
    table.update(counts.comparisons(**table))
    for k,t in table.items():
        for j in range(0,len(t),480):output(f"hawser_{k}_{j//480+1:03d}.csv",t[j:j+480])
    counts.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
