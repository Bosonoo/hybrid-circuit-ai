"""JOINERY. Validate the actual unassisted author and every later response."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from joinery_live import folder,original,ARMS,read,pin,sha,LIMIT,DECK,code
from vignette_report import Lexicon,book,measurements,output
import joinery_live_counts as receipt


def report(h):
    table=dict(runs=[],items=[],prior=[])
    for i in (1,2,3):
        if not all((folder(h,i,a)/"repeat.json").exists()for a in ARMS):continue
        lex=Lexicon(h,i)
        previous=original(h,i)
        for a in ARMS:
            f=folder(h,i,a)
            first,second=[read(f/(part+".json"))for part in ("exam","repeat")]
            d=first["proof"]
            assert d==second["proof"]and pin(d)==first["stamp"]==second["stamp"]
            assert (d["seed"],d["arm"],d["deck"],d["limit"])==(i,a,DECK,LIMIT)
            assert d["scripts"]==code()and d["model"]["prior"]==pin(previous)
            earlier=list(book.annotate(d["earlier"],i,a,lex,LIMIT))
            sample=list(measurements(i,a,lex,d))
            table["runs"].append(dict(seed=i,arm=a,**d["model"],deck=DECK,steps=d["steps"],
                   scripts=pin(d["scripts"]),regression=pin(earlier),items=pin(sample),
                   exam=first["stamp"],repeat=sha(f/"repeat.json"),
                   first_ms=round(first["seconds"]*1000),replay_ms=round(second["seconds"]*1000),
                   peak=max(first["peak"],second["peak"]),temp=max(first["temp"],second["temp"])))
            table["items"].extend(sample)
            table["prior"].extend(earlier)
    table.update(receipt.total(**table))
    for name,data in table.items():
        for row in range(0,len(data),480):
            output(f"joinerylive_{name}_{row//480+1:03d}.csv",data[row:row+480])
    receipt.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
