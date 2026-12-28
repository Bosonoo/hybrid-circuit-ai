"""HALYARD. Recount every independently replayed reply and both directions of each transplant."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import halyard_run as run
import halyard_counts as counts
from halyard_run import PAIRS,CROSS,pin,read,sha,deck,NAMES
from cargolive_report import packet,Lexicon,judge,output
from loom_counts import rows
from postscript import view


def items(i,z,ref,lex):
    archive={(x["arm"],x["panel"],x["j"]):x for x in rows("items","hawser")
             if x["seed"]==i and x["arm"]in ("remote","writer")}
    for r,p in PAIRS:
        for a,mask in CROSS.items():
            for j in range(48,96):
                k,n=divmod(j,12)
                donor=ref["data"][str(k)][p]
                block=z["data"][str(k)][r]
                chosen=block["arms"][a]
                doc=chosen["output"]
                t=deck()[j]
                before=[packet(x,n,lex)for x in donor["prefix"]]
                candidate=packet(doc,n,lex);later=packet(chosen["follow"],n,lex)
                u=judge(candidate,later,before,(*t[:-1],{"act":run.visit(t,p)[0]}),"act")
                u["panel"]=r
                local=archive["remote",r,j]
                u["internal"]=local["internal"]
                if a in ("remote","writer"):
                    old=archive[a,r,j]
                    assert old["received"]==pin(doc["lexical"][n])
                    assert old["body"]==doc["tape"]["start"]and old["state"]==chosen["saved"]
                    if a=="writer":
                        # The hybrid histories do not exchange prior replies. Match
                        # all properties of the newly spoken output and follow-up.
                        assert all(old[v]==u[v]for v in ("response","attempt","post","done","words",
                            "facts","need","use","effect","finish","strict","later","internal"))
                        assert old["prompt"]==pin(run.visit(t,r)[0])
                    else:assert all(old[v]==q for v,q in u.items())
                result,_=view(doc,n,lex,u)
                cells={v:row[n]for v,row in zip(NAMES,block["different"],strict=True)}
                yield dict(seed=i,arm=a,j=j,**u,**cells,mask=mask,initial=chosen["initial"],
                       same=local["same"],received=doc["tape"]["start"],state=chosen["saved"],
                       lexical=pin(doc["lexical"][n]),hidden=doc["signals"],**{v:result[v]for v in
                       ("note","first_period","five","raw_end","via_end","other_short","empty","continued")})


def report(h):
    table=dict(runs=[],items=[])
    for i in (1,2,3):
        d=run.place(h,i)
        if not (d/"repeat.json").is_file():continue
        x,y=[read(d/(a+".json"))for a in ("exam","repeat")]
        z=x["proof"]
        cfg=z["cfg"]
        assert z==y["proof"]and pin(z)==x["stamp"]==y["stamp"]
        ref,control=run.source(h,i)
        assert pin(control)==cfg['control']
        assert cfg["model"]==ref["cfg"]["model"]and cfg["code"]==run.code()
        assert cfg["seed"]==i and cfg["parent"]==pin(ref)
        data=list(items(i,z,ref,Lexicon(h,i)))
        table["items"].extend(data)
        table["runs"].append(dict(seed=i,exam=x["stamp"],repeat=sha(d/"repeat.json"),
            model=cfg["model"],parent=cfg["parent"],control=cfg["control"],scripts=pin(cfg["code"]),ticks=z["ticks"],items=pin(data),
            peak=max(x["peak"],y["peak"]),temp=max(x["temp"],y["temp"]),
            exam_ms=round(x["seconds"]*1000),repeat_ms=round(y["seconds"]*1000)))
    table.update(counts.comparisons(**table))
    for k,t in table.items():
        for j in range(0,len(t),480):output(f"halyard_{k}_{j//480+1:03d}.csv",t[j:j+480])
    counts.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
