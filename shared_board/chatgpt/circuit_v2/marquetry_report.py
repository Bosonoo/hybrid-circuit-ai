"""MARQUETRY. Require all five repeats within each start, without displaying generated text."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import marquetry_free as grade
from marquetry_read import tr,w,sha,read,pin,SHORTER,scripts,path
from brocade_report import answer
from brocade_counts import short
from report import output


def annotate(log,i,a,lex):
    for n,(panel,j,opening,roles,first,front,qs)in enumerate(w.deck()):
        t=n%12
        now=log[str(n-t)]
        replies=[now["opening"]]
        for pos in range(6):replies.extend(now["branches"][str(pos)]["answers"])
        assert len(replies)==10
        for k,r in enumerate(replies,-1):
            actual=answer(r,t,lex,SHORTER)
            quiet=int(actual[2]and not actual[1])
            available=correct=miss=access=0
            line,role,place=(opening,0,-1)if k<0 else qs[k]
            if k in (-1,4):
                right=quiet
            else:
                person=first if k>4 else (k%2)^(k//2)
                target=roles[person][role-2]
                other=roles[1-person][role-2]
                right=int(short(actual,target))
                miss=int(short(actual,other))
                ids=[*lex.ids(target),3]
                pos=(role-2)*5
                available=int(len(ids)<=5 and r["lexical"][t][pos:pos+len(ids)]==ids)
                access=int(r["choice"][t]==role and r["location"][t]==place)
            yield dict(seed=i,arm=a,panel=panel,j=j,k=k,wanted=role,site=place,action=r["choice"][t],
                address=r["location"][t],intent=access,available=available,ended=int(actual[2]),right=right,
                quiet=quiet,rival=miss,bad=actual[-1],trigger=int(actual[3][0]!=3),route=actual[4][0],
                pieces=len(actual[1]),request=pin(line),response=pin(actual[1]),memory=r["rowquery"][t])


def report(home):
    writers=[]
    answers=[]
    for i in (1,2,3):
        if not all((path(home,i,a)/"repeat.json").is_file()for a in w.FITS):continue
        lex=w.Lexicon(home,i)
        for a in w.FITS:
            d=path(home,i,a)
            x,y=[read(d/(s+".json"))for s in ("exam","repeat")]
            p=x["proof"]
            assert p==y["proof"]and x["stamp"]==y["stamp"]==pin(p)
            assert (i,a,scripts(),tr.DECK,SHORTER)==(p["seed"],p["arm"],p["scripts"],p["deck"],p["limit"])
            model=p["model"]
            records=list(annotate(p["records"],i,a,lex))
            answers+=records
            writers.append(dict(seed=i,arm=a,parameters=model["n"],model=model["model"],fit=model["fit"],
                parity=model["parity"],exam=x["stamp"],repeat=sha(d/"repeat.json"),payload=pin(records),
                source=pin(scripts()),ticks=p["steps"],peak=max(x["peak"],y["peak"]),temp=max(x["temp"],y["temp"]),
                first_ms=round(x["seconds"]*1000),repeat_ms=round(y["seconds"]*1000)))
    for k,t in dict(writers=writers,answers=answers,**grade.collect(writers,answers)).items():
        for j in range(0,len(t),384):output(f"marquetry_{k}_{j//384+1:03d}.csv",t[j:j+384])
    grade.verify()


if __name__=="__main__":report(Path(sys.argv[1]))
