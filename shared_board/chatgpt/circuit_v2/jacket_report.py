"""Export only submitted piece fingerprints, counts, diagnostic scores and run evidence."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import jacket_run as runner
from jacket_counts import ARMS as WRITERS,PARTS,check,total
import frontporch_counts as review
from frontporch_cases import STARTS,PANELS,STYLES,ORDER,history,pin,Lexicon
from report import output


def extract(home,i,a,lex):
    d=runner.folder(home,i,a)
    f=d/"repeat.json"
    x,y=runner.read(d/"exam.json"),runner.read(f)
    v=x["proof"]
    assert v==y["proof"]and pin(v)==x["stamp"]==y["stamp"]
    assert v["scripts"]==runner.scripts()and v["limit"]==128 and v["deck"]==runner.PIN
    assert v["seed"]==i and v["arm"]==a
    tag=dict(seed=i,arm=a)
    items=[]
    for style in STYLES:
        for j in range(48):
            sample=history(j,style)
            panel=sample["panel"]
            p=v["logs"][panel]
            replies=[p["opening"],*p["visits"][style]["replies"]]
            assert len(replies)==len(ORDER[panel])
            for k,log in enumerate(replies):
                result=review.mark(sample,j%12,log,lex,v["limit"])(k)
                items.append(dict(**tag,**result))
    names=v["source"]
    assert pin(names)==v["parent"]
    info=dict(old=names["old"],new=names["new"],lesson=names["lesson"],anchor=names["anchor"])
    for k in PARTS:
        info[k]=v["groups"][k]
        info[k+"_n"]=names["counts"][k]
        info[k+"_0"]=names["before"][k]
        info[k+"_1"]=names["after"][k]
    return dict(**tag,**info,model=v["model"],n=52631190,deck=v["deck"],parent=v["parent"],exam=x["stamp"],
                repeat=runner.sha(f),answers=pin(items),scripts=pin(v["scripts"]),ticks=v["ticks"],
                peak=max(x["peak"],y["peak"]),warm=max(x["warm"],y["warm"]),
                init_ms=round(x['setup']*1000),start_ms=round(y['setup']*1000),first_ms=round(x["seconds"]*1000),again_ms=round(y["seconds"]*1000)),items


def report(home):
    runs=[]
    trials=[]
    for i in STARTS:
        if not all((runner.folder(home,i,a)/"repeat.json").is_file()for a in WRITERS):continue
        lex=Lexicon(home,i)
        for a in WRITERS:
            record,rows=extract(home,i,a,lex)
            runs.append(record)
            trials.extend(rows)
    assert runs
    export=dict(runs=runs,items=trials,**total(runs,trials))
    for k,series in export.items():
        for offset in range(0,len(series),320):
            output(f"jacket_{k}_{offset//320+1:03d}.csv",series[offset:offset+320])
    check()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
