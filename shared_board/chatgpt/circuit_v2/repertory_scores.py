"""REPERTORY. Rebuild all compact tests and curve receipts from verified runs."""
from pathlib import Path
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from repertory_counts import total,verify
from repertory_curve import read,sha,pin,fit,ARMS,MAP,place,code,earlier,PUBLIC,LIMIT
import playroom_report as stories
import matinee_report as practice
from report import output


def visit_rows(i,a,b,z,lex):
    with patch.object(practice,"PANELS",("exact","cancel")):
        tried=list(practice.grade(dict(source=MAP[a][0],trials=z["practice"]),lex,i,a,{}))
    with patch.object(stories,"PANELS",PUBLIC),patch.object(stories,"EARLIER",()):
        held=list(stories.examine(i,a,dict(challenge=z["deck"],trials=z["free"]),lex,{}))
    for trial,items in ((True,tried),(False,held)):
        for t in items:
            p=t["panel"]
            if trial:p="practice"if p=="exact"else"withdraw"
            u={k:t[k]for k in ("j","prompt","pieces","ended","mentions","problem","action","result",
                             "follow","excess","quiet","eligible","response","route","after","attempt")}
            v=t["problem"]*t["action"]*t["result"]
            yield dict(seed=i,arm=a,cycle=b,panel=p,literal=v,delivered=t["eligible"]*v,
                    invalid=t["invalid"if trial else"raw"],**u)


def report(h):
    runs=[];visits=[];steps=[];guided=[]
    for i in (1,2,3):
        lex=None
        for b in (1,2,3,4):
            for a in ARMS:
                d=place(h,i,a,b)
                if not (d/"repeat.json").is_file():continue
                x,y=(read(d/(key+".json"))for key in ("exam","repeat"))
                z=x["proof"];mark=z["model"]
                assert z==y["proof"]and x["stamp"]==y["stamp"]==pin(z)
                assert z["code"]==code()and z["limit"]==LIMIT
                assert (z["seed"],z["arm"],z["cycle"])==(i,a,b)
                record=fit.snapshot(h,i,a,b)
                cfg=record["cfg"]
                assert mark["snapshot"]==record["mark"]["file"]and mark["trained"]==record["mark"]["model"]
                if b==1:
                    assert (z["practice"],z["free"],z["model"])==earlier(h,i,a)
                if lex is None:lex=practice.Lexicon(h,i)
                tag=dict(seed=i,arm=a,cycle=b)
                u=[];v=[];w=[]
                for r in record["tape"]:
                    u.append(dict(**tag,**{k:r[k]for k in ("j","ordinary","joint","ticks","live","pieces",
                      "marked","prompt","precise","lesson","aligned","rehearsal","retained")},
                      model=r.get("model","none"),optim=r.get("optim","none"),samples="/".join(r["samples"]),
                      grad=round(r["grad"]*1.e6),return_grad=round(r["return_grad"]*1.e9),
                      weakest=round(r.get("weakest",0)*1.e9),loss=round(r["cost"]*1.e6),
                      gradients=r.get("gradients","none")))
                v=[dict(**tag,**r)for r in z["guided"]]
                w=list(visit_rows(i,a,b,z,lex))
                metrics=read(fit.place(h,i,a,b)/"pre.json")
                steps.extend(u);guided.extend(v);visits.extend(w)
                runs.append(dict(**tag,model=mark["model"],n=mark["n"],trained=mark["trained"],
                   adjust=cfg["adjust"],checkpoint=mark["snapshot"],first=cfg["first"],reader=mark["reader"],
                   course=cfg["course"],deck=z["deck"],cfg=pin(cfg),code=pin(z["code"]),steps=pin(u),
                   guided=pin(v),visits=pin(w),exam=x["stamp"],repeat=sha(d/"repeat.json"),ticks=z["ticks"],
                   fit_ms=round(1000*record["total"]),pre_ms=round(1000*metrics["total"]),
                   upper=round(record["upper"]),replay=record["repeat"],exam_ms=round(1000*x["seconds"]),
                   repeat_ms=round(1000*y["seconds"]),peak=max(x["peak"],y["peak"],record["peak"]),
                   temperature=max(x["temp"],y["temp"],record["warm"])))
    data=dict(runs=runs,steps=steps,guided=guided,visits=visits)
    data.update(total(**data))
    for k,g in data.items():
        for j in range(0,len(g),320):output(f"repertory_{k}_{j//320+1:03d}.csv",g[j:j+320])
    verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
