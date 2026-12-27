"""SPLICE. Verified private recordings to anonymous per-branch statistics."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from splice_run import path,scripts,LIMIT,world,read,sha,pin
from splice_cases import KINDS,Lexicon,SITES
from brocade_report import answer
import brocade_counts as g
from report import output
import splice_counts as check


def split(first,other):
    for k,(a,b)in enumerate(zip(first,other)):
        if a!=b:return k
    assert first==other
    return -1


def collect(home,i):
    d=path(home,i)
    x,y=[read(d/(key+".json"))for key in ("exam","repeat")]
    p=x["proof"]
    assert p==y["proof"]and p["seed"]==i and pin(p)==x["stamp"]==y["stamp"] and p["scripts"]==scripts()
    lex=Lexicon(home,i)
    items=[]
    marks=[]
    for mode in KINDS:
        for j,(_,_,roles,_)in enumerate(world.deck()):
            k=j%12
            book=p["logs"][str(j-k)]
            entry=book["items"][mode]
            terms=entry["probe"][k]
            a=answer(book["items"]["both"]["free"],k,lex,LIMIT)
            b=answer(entry["free"],k,lex,LIMIT)
            attempts=[s for s in entry["free"]["tape"]["ids"][k]if s>=0]
            primary=[s for s in book["items"]["both"]["free"]["tape"]["ids"][k]if s>=0]
            first=split(primary,attempts)
            assert len(terms["path"])==terms["n"]==len(primary)
            assert terms["flip"]==first,(i,mode,j,terms["flip"],first)
            def scored(frames):return g.content(b[0],frames,False,(set(),set()),b[2])
            right=scored(roles)
            opposite=scored(roles[::-1])
            ref=g.segments(a[0])
            other=g.segments(b[0])
            both=int(min(len(ref),len(other))>=2)
            match=int(both and ref[1]==other[1])
            sites=terms["sites"]
            early=terms["tv"]
            tool=terms["compare"]
            details=dict(seed=i,mode=mode,j=j)
            for key in SITES:
                if key in sites:marks.append(dict(**details,site=key,**sites[key]))
            items.append(dict(**details,history=book["start"],free=pin(b[1]),audit=pin(terms),
                origin=terms["probs"],currents=terms["activity"],signal=terms["signals"],
                first=first,flip=terms["flip"],tv=early,hidden=terms["hidden"],delta=terms["delta"],
                gain=terms["gain"],amp=terms["drive"],empty=int(not b[1]),bad=b[5],n=terms["n"],
                free_story=right["story"],fact=right["fields"],opposite=opposite["fields"],
                verb_ok=right["event"],outcome=right["outcome"],ever=int(early>=0),
                h12=int(terms["hidden"]>=0),earlier=int(terms["below"]>0),same_winner=int(first<0),
                problem=both,same_problem=match,held=int(early>=0 and match),
                before=int("verb"in sites and 0<=early<sites["verb"]["at"]),
                noun_ok=int(bool(tool)),noun_win=int(bool(tool)and tool["right"]>tool["other"]),
                noun_margin=tool.get("right",0)-tool.get("other",0)))
    meta=dict(seed=i,cases=p["cases"],model=p["model"],source=p["source"],exam=x["stamp"],
           reverse=sha(d/"repeat.json"),scripts=pin(scripts()),ticks=p["ticks"],peak=max(x["peak"],y["peak"]),
           temp=max(x["temp"],y["temp"]),first_ms=round(1000*x["seconds"]),repeat_ms=round(1000*y["seconds"]),
           answers=pin(items),landmarks=pin(marks))
    return meta,items,marks


def main(home):
    runs=[]
    stats=[]
    details=[]
    for i in (1,2,3):
        if (path(home,i)/"repeat.json").exists():
            a,b,c=collect(home,i)
            runs.append(a);stats.extend(b);details.extend(c)
    tables=dict(runs=runs,items=stats,marks=details,**check.total(runs,stats,details))
    for k,v in tables.items():
        for j in range(0,len(v),480):output(f"splice_{k}_{j//480+1:03d}.csv",v[j:j+480])
    check.verify()


if __name__=="__main__":main(Path(sys.argv[1]))
