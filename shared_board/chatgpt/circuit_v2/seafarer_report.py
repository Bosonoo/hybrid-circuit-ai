"""SEAFARER. Match the old free-answer rubric, retaining raw and applied outcomes separately."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from archway_report import score,Lexicon,short,output
from seafarer_run import ARMS,LIMIT,path,scripts,read,sha,pin,VISITS,DECK,cases
from seafarer_counts import collect,verify


def history(t,i,a,lex):
    for n,(deck,d)in enumerate(VISITS):
        physical=cases.cases(n)
        for j,row in enumerate(physical):
            b=j%12
            tag=dict(seed=i,arm=a,deck=deck,depth=d,j=j)
            entry=t[str(n)][str(j-b)]
            for pos,(line,state)in enumerate(zip(row[0]if d else (row[0],),entry["opens"],strict=True)):
                mark,_=score(state,b,lex,"","open")
                mark["reported_depth"]=mark.pop("depth")
                yield dict(**tag,k=-1-pos,kind="open",**mark,option=0,rival=0,visible=0,
                    prompt=pin(line),history=entry["mark"])
            for p in range(6 if d else 1):
                state=entry["branches"][str(p)]["record"]
                if d:
                    text=row[1][p]if p<4 else row[p-1]
                    kind=("outer"if p%2 else "nearest")if p<4 else ("wait"if p==4 else "absent")
                    want=row[2][-1 if p%2 else 1]if p<4 else ""
                else:_,text,want,kind=row
                mark,got=score(state,b,lex,want,kind)
                mark["reported_depth"]=mark.pop("depth")
                option=rival=visible=0
                if d and p<4:
                    option=int(d>1 and short(got,row[2][1 if p%2 else -1]))
                    rival=int(short(got,physical[j^1][2][-1 if p%2 else 1]))
                    index=(1+p%2)*5
                    seq=[*lex.ids(want),3]
                    visible=int(len(seq)<=5 and state["lexical"][b][index:index+len(seq)]==seq)
                yield dict(**tag,k=p,kind=kind,**mark,option=option,rival=rival,visible=visible,
                           prompt=pin(text),history=entry["mark"])


def main(home):
    writers=[]
    answers=[]
    for i in (1,2,3):
        if not all((path(home,i,a)/"repeat.json").is_file()for a in ARMS):continue
        lex=Lexicon(home,i)
        for a in ARMS:
            d=path(home,i,a)
            x,y=[read(d/(s+".json"))for s in ("exam","repeat")]
            p=x["proof"]
            assert p==y["proof"]and x["stamp"]==y["stamp"]==pin(p)
            assert (i,a,scripts(),DECK,LIMIT)==(p["seed"],p["arm"],p["scripts"],p["deck"],p["limit"])
            records=list(history(p["records"],i,a,lex))
            answers+=records
            writers.append(dict(seed=i,arm=a,**p["model"],exam=x["stamp"],repeat=sha(d/"repeat.json"),
                items=pin(records),source=pin(scripts()),ticks=p["steps"],peak=max(x["peak"],y["peak"]),
                temp=max(x["temp"],y["temp"]),first_ms=round(x["seconds"]*1000),
                repeat_ms=round(y["seconds"]*1000),signature=p["deck"]))
    for k,t in dict(writers=writers,answers=answers,**collect(writers,answers)).items():
        for j in range(0,len(t),480):output(f"seafarer_{k}_{j//480+1:03d}.csv",t[j:j+480])
    verify()


if __name__=="__main__":main(Path(sys.argv[1]))
