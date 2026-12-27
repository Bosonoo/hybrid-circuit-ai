"""ARCHWAY. Account for every output before and after the author's normal vocabulary mask."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from archway_read import SHORTER,read,sha,path,scripts,pin,challenge as c,w,rows
from threader_cases import Lexicon
from brocade_report import answer
from brocade_counts import short
import archway_free as review
from report import output


def score(arr,j,lex,want,kind):
    got=answer(arr,j,lex,SHORTER)
    if kind=="chat":right=int(got[2]and got[0].strip()==want)
    elif kind in ("wait","absent","stop","open"):right=int(got[2]and not got[1])
    else:right=int(short(got,want))
    index=dict(decision=-1,target=-1,depth=-1,work=-1)
    for k in index:
        if k in arr:index[k]=arr[k][j]
    return dict(**index,ok=right,stop=int(got[2]),size=len(got[1]),bad=got[-1],first=got[4][0],
                initial=got[3][0],attempt=int(got[3][0]!=3),delivered=int(bool(got[1])),
                response=pin(got[1]),full=pin(got[3]),tie=arr["ties"][j]),got


def answer_rows(t,i,a,lex):
    for mode in c.CHOICES:
        for d in (0,*c.DEPTHS):
            for j,row in enumerate(c.cases(d)if d else c.prior()):
                k=j%12
                item=t[mode][str(d)][str(j-k)]
                intro=row[0]if d else (row[0],)
                for p,(line,state)in enumerate(zip(intro,item["opens"],strict=True)):
                    match,_=score(state,k,lex,"","open")
                    yield dict(seed=i,arm=a,mode=mode,n=d,j=j,k=-1-p,kind="open",**match,
                               option=0,rival=0,visible=0,prompt=pin(line),history=item["mark"])
                for p in range(6 if d else 1):
                    state=item["branches"][str(p)]["record"]
                    alternate=available=other=0
                    if d:
                        text=row[1][p]if p<4 else row[p-1]
                        role="outer"if p%2 else "nearest"
                        kind=role if p<4 else "wait"if p==4 else "absent"
                        want=row[2][-1 if p%2 else 1]if p<4 else ""
                    else:
                        _,text,want,kind=row
                    match,got=score(state,k,lex,want,kind)
                    if d and p<4:
                        alternate=int(d>1 and short(got,row[2][1 if p%2 else -1]))
                        other=int(short(got,c.cases(d)[j^1][2][-1 if p%2 else 1]))
                        index=(1+p%2)*5
                        seq=[*lex.ids(want),3]
                        available=int(len(seq)<=5 and state["lexical"][k][index:index+len(seq)]==seq)
                    yield dict(seed=i,arm=a,mode=mode,n=d,j=j,k=p,kind=kind,**match,option=alternate,
                            rival=other,visible=available,prompt=pin(text),history=item["mark"])


def main(home):
    writers=[]
    answers=[]
    for i in (1,2,3):
        if not all((path(home,i,a)/"repeat.json").is_file()for a in w.FAMILIES):continue
        lex=Lexicon(home,i)
        for a in w.FAMILIES:
            d=path(home,i,a)
            x,y=[read(d/(s+".json"))for s in ("exam","repeat")]
            p=x["proof"]
            assert p==y["proof"]and x["stamp"]==y["stamp"]==pin(p)
            assert (i,a,scripts(),c.signature(),SHORTER)==(p["seed"],p["arm"],p["scripts"],p["deck"],p["limit"])
            assert SHORTER==c.LIMIT
            model=p["model"]
            records=list(answer_rows(p["records"],i,a,lex))
            answers+=records
            writers.append(dict(seed=i,arm=a,**model,exam=x["stamp"],repeat=sha(d/"repeat.json"),items=pin(records),
                source=pin(scripts()),ticks=p["steps"],peak=max(x["peak"],y["peak"]),temp=max(x["temp"],y["temp"]),
                first_ms=round(x["seconds"]*1000),repeat_ms=round(y["seconds"]*1000),signature=p["deck"]))
    for k,t in dict(writers=writers,answers=answers,**review.collect(writers,answers)).items():
        for j in range(0,len(t),512):output(f"archway_{k}_{j//512+1:03d}.csv",t[j:j+512])
    review.verify()


if __name__=="__main__":main(Path(sys.argv[1]))
