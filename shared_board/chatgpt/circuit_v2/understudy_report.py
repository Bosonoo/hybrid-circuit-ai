"""UNDERSTUDY. Pin both readers, confirm free identity and share counts, not prose."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import understudy_run as run
from understudy_run import read,sha,pin,READERS
from understudy_counts import total,verify,FLOAT
from matinee_report import Lexicon,grade,output


def report(h,src):
    runs=[];items=[]
    for i in (1,2,3):
        if not all((run.place(h,src,i,a)/"repeat.json").is_file()for a in run.ARMS[src]):continue
        lex=Lexicon(h,i)
        for a in run.ARMS[src]:
            d=run.place(h,src,i,a)
            x,y=[read(d/(p+".json"))for p in ("exam","repeat")]
            z=x["proof"]
            assert z==y["proof"]and pin(z)==x["stamp"]==y["stamp"]
            assert z["code"]==run.code(src)and z["seed"]==i and z["arm"]==a and z["source"]==src
            ref=run.reference(h,src,i,a)
            assert z["snapshot"]==ref["exam"]and z["results"]["deploy"]["trials"]==ref["trials"]
            assert ref["model"]["trained"]==z["trained"]
            g=[];tag={}
            for mode in READERS:
                data=z["results"][mode]
                tag.update({mode:data["model"],mode+"_ticks":data["ticks"],mode+"_n":data["n"]})
                for v in grade(dict(data,source=src),lex,i,a,{}):
                    r,k=divmod(v["j"],12)
                    p=v["panel"]
                    example=data["marks"][r]["exact"if p=="cancel"else p][k]
                    numbers={key:(round(value*1.e6)if key in FLOAT else value)for key,value in example.items()}
                    if p=="cancel":numbers={k:"none"if type(t)is str else -1 for k,t in numbers.items()}
                    assert not numbers.keys()&v.keys()
                    g.append(dict(**v,reader=mode,**numbers))
            runs.append(dict(seed=i,arm=a,snapshot=z["snapshot"],deck=z["deck"],trained=z["trained"],
               code=pin(z["code"]),exam=x["stamp"],repeat=sha(d/"repeat.json"),
               exam_ms=round(x["seconds"]*1000),repeat_ms=round(y["seconds"]*1000),
               peak=max(x["peak"],y["peak"]),temp=max(x["temp"],y["temp"]),items=pin(g),**tag))
            items.extend(g)
    counts=dict(runs=runs,items=items)
    data=total(src,**counts)
    for k,v in {**counts,**data}.items():
        for j in range(0,len(v),384):output(f"understudy{src}_{k}_{j//384+1:03d}.csv",v[j:j+384])
    verify(src)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]),sys.argv[2])
