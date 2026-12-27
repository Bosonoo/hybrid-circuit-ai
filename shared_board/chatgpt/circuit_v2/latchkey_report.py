"""LATCHKEY. Compare spontaneous answers after the fixed examination."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from latchkey_read import (take,files,MODES,DECK,u,w,read,sha,pin,SHORTER,rows)
from brocade_report import answer
from brocade_counts import short
from report import output
import latchkey_free as score


def annotate(i,a,hist,lex):
    for g,j,opening,roles,turns in w.deck():
        z=48*g+j
        t=z%12
        q=hist[str(z-t)]
        start=answer(q["opening"],t,lex,SHORTER)
        for k in range(2):
            (_,name,place),(_,alt,diff)=(roles[k],roles[1-k])
            for m in MODES:
                branch=q["tests"][str(k)][m]
                r=branch["turns"]
                x,y,end=[answer(v,t,lex,SHORTER)for v in r]
                quiet=lambda v:int(v[2]and not v[1])
                raw=sum(v[3][0]!=3 for v in (start,end))
                spoken=2-quiet(start)-quiet(end)
                bad=sum(v[-1]for v in (start,x,y,end))
                first,second=int(short(x,name)),int(short(y,place))
                other=int(short(x,alt)and short(y,diff))
                fully=int(all(v[2]for v in (start,x,y,end)))
                complete=int(first and second and fully and not(raw or spoken or bad))
                def ready(v,key,b):
                    ids=[*lex.ids(key),3]
                    return len(ids)<=5 and v["lexical"][t][b:b+len(ids)]==ids
                readable=int(ready(r[0],name,5)and ready(r[1],place,10))
                act=int(r[0]["choice"][t]==3 and r[1]["choice"][t]==4)
                at=int(all(v["location"][t]==turns[k]["named"][b][2]for b,v in enumerate(r[:2])))
                yield dict(seed=i,arm=a,panel=w.PANELS[g],row=j,item=k,mode=m,opened=quiet(start),
                       named=first,placed=second,both=first*second,rival=other,fresh=readable,
                       quiet=quiet(end),raw=raw,spoken=spoken,bad=bad,ended=fully,address=at,action=act,
                       usable=act*at,complete=complete,identity=pin([list(z[1])for z in (start,x,y,end)]),
                       path=pin([z["rowquery"][t]for z in r]),body=branch["ending"])


def run(home):
    runs=[]
    allrows=[]
    for i in (1,2,3):
        if not all((take(home,i,a)/"repeat.json").is_file()for a in w.ARMS):continue
        lex=w.t.Lexicon(home,i)
        for a in w.ARMS:
            d=take(home,i,a)
            x,y=[read(d/(s+".json"))for s in ("exam","repeat")]
            p=x["proof"]
            assert p==y["proof"]and x["mark"]==y["mark"]==pin(p)
            assert p["seed"]==i and p["arm"]==a and p["deck"]==DECK and p["limit"]==SHORTER and p["source"]==files()
            data=list(annotate(i,a,p["history"],lex))
            allrows.extend(data)
            r=p["model"]
            assert r["gate"]==u.u.load(home,i,a)[1]["mark"]["file"]
            runs.append(dict(seed=i,arm=a,parameters=r["parameters"],model=r["model"],mask=r["mask"],
                        gate=r["gate"],probe=p["exam"],exam=x["mark"],replay=sha(d/"repeat.json"),source=pin(files()),
                        items=pin(data),ticks=p["ticks"],peak=max(x["peak"],y["peak"]),temp=max(x["temp"],y["temp"]),
                        first_ms=round(x["seconds"]*1000),repeat_ms=round(y["seconds"]*1000)))
    for k,d in dict(writers=runs,answers=allrows,**score.total(runs,allrows)).items():
        for j in range(0,len(d),384):output(f"latchkey_{k}_{j//384+1:03d}.csv",d[j:j+384])
    score.verify()


if __name__=="__main__":run(Path(sys.argv[1]))
