"""THREADER2. Original free-language scoring, prepared on the revised course."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from collections import defaultdict
from threader2_run import (u,hall,names,read,sha,pin,SET,FORMS,schedule,SHORTER)
from threader_report import marks,export
import threader2_counts as counts


def grade(home):
    table=defaultdict(list)
    for i in (1,2,3):
        if not all((hall(home,i,a)/"repeat.json").exists()for a in SET):continue
        lex=u.w.Lexicon(home,i)
        cases=schedule(lex)
        assert pin(cases)==u.DECK
        for a in SET:
            d=hall(home,i,a)
            x,y=[read(d/(n+".json"))for n in ("exam","repeat")]
            p=x["proof"]
            assert p==y["proof"]and x["hash"]==y["hash"]==pin(p)
            assert (p["deck"],p["files"],p["limit"],p["seed"],p["arm"])==(u.DECK,names(),SHORTER,i,a)
            h=p["header"]
            assert a=="parent"or h["gate"]==u.load(home,i,a)[1]["mark"]["file"]
            table["runs"].append(dict(seed=i,arm=a,parameters=h["parameters"],model=h["model"],base=h["base"],
                original=h["original"],probe=h["probe"],trained=h["gate"],mask=h["mask"],
                deck=p["deck"],scripts=pin(p["files"]),exam=x["hash"],replay=sha(d/"repeat.json"),
                initial=p["initial"],ticks=p["ticks"],temp=max(x["temp"],y["temp"]),
                peak=max(x["peak"],y["peak"]),first_ms=round(1000*x["seconds"]),repeat_ms=round(1000*y["seconds"])))
            table["visits"].extend(marks(lex,i,a,p["logs"],cases))
    table.update(counts.count(table))
    export(table,counts.MAIN)
    counts.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    grade(Path(sys.argv[1]))
