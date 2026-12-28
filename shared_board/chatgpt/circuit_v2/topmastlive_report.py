"""TOPMASTLIVE. Use the same old graders and replay verification."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import topmastlive_counts as count
import topmastlive_run as run
from topmastlive_run import ARMS
from cargolive_report import checked,Lexicon,challenge,annotate,pin,output,items


def report(h):
    table={k:[]for k in count.FILES}
    for i in (1,2,3):
        if not all((run.place(h,i,a)/"repeat.json").exists()for a in ARMS):continue
        lex=Lexicon(h,i)
        ref=run.source(h,i)
        for a in ARMS:
            z,x,y,checksum=checked(run.place(h,i,a))
            cfg=z["cfg"]
            assert cfg["scripts"]==run.code()and (cfg["seed"],cfg["arm"])==(i,a)
            assert cfg["parent"]==pin(ref)and cfg["probe"]==ref["cfg"]["probe"]and z["scope"][0]==ref["scope"][0]
            before=list(annotate(z["earlier"],i,a,lex,run.LIMIT))
            extra=list(challenge(i,a,z,lex))
            assert len(extra)==576 and all(w["phase"]=="after"for w in extra[288:])
            checked_items=list(items(i,a,z,lex))
            data=dict(items=checked_items,prior=before,orders=extra[288:])
            for k,g in data.items():table[k].extend(g)
            table["runs"].append(dict(**{k:v for k,v in cfg.items()if k not in ("scripts","engine")},
                  steps=z["steps"],scripts=pin(cfg["scripts"]),exam=x["stamp"],repeat=checksum,
                  peak=max(x["peak"],y["peak"]),temp=max(x["temp"],y["temp"]),
                  exam_ms=round(x["seconds"]*1000),repeat_ms=round(y["seconds"]*1000),
                  **{k:pin(g)for k,g in data.items()}))
    table.update(count.total(**table))
    for k,g in table.items():
        for b in range(0,len(g),480):output(f"topmastlive_{k}_{b//480+1:03d}.csv",g[b:b+480])
    count.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
