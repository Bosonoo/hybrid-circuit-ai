"""WORDFRONT. Compare frozen CPU contacts with the archived live writers on shared prompts."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from wordfront_run import code,place,read,sha,fit,audit,pin
from wordfront_cases import prompt
from wordfront_counts import total,verify,ENDPOINT,rows
from report import output


def shared(items,source,arm):
    ref={(r["seed"],r["panel"],r["j"]):r for r in rows("items",source)
         if r["panel"]in ENDPOINT.values()and r["arm"]==arm and r["j"]>=48}
    if not ref:return []
    out=[]
    for r in items:
        if r["stop"]or r["panel"]not in ENDPOINT:continue
        u=ref.get((r["seed"],ENDPOINT[r["panel"]],r["j"]))
        if u is None:continue
        assert u["prompt"]==pin((prompt(r["j"],r["panel"],0),))
        out.append(dict(seed=r["seed"],source=source,arm=arm,panel=r["panel"],j=r["j"],
                 same_choice=int(r["choice"]==u["now"]),same_read=int(r["active"]==u["active"]),
                 same_protect=int(r["protect"]==u["protect"]),same_answer=int(r["internal"]==u["internal"]),
                 main_command=u["now"],main_internal=u["internal"],main_quiet=u["quiet"],
                 main_finished=u["whole"],main_later=u["later"],main_raw=u["raw"]))
    return out


def report(h):
    fit.setup()
    runs=[];items=[]
    for i in (1,2,3):
        d=place(h,i)
        if not (d/"repeat.json").exists():continue
        x,y=[read(d/(p+".json"))for p in ("exam","repeat")]
        z=x["proof"]
        assert z==y["proof"]and pin(z)==x["stamp"]==y["stamp"]
        cfg=z["cfg"].copy()
        assert cfg["seed"]==i and cfg["code"]==code()and audit()==cfg["deck"]
        cfg["code"]=pin(cfg["code"])
        data=[dict(seed=i,**r)for g in z["batches"]for test in g["tests"]for r in test["items"]]
        assert len(data)==1728
        runs.append(dict(**cfg,exam=x["stamp"],repeat=sha(d/"repeat.json"),items=pin(data),
                    exam_ms=round(1000*x["seconds"]),repeat_ms=round(1000*y["seconds"])))
        items.extend(data)
    assert runs
    aligned=[]
    for source,arm in (("longkeel","twelve"),("sparekeylive","need")):
        aligned.extend(shared(items,source,arm))
    assert aligned
    for k in ("same_choice","same_read","same_protect","same_answer"):
        print("cpu",k,sum(r[k]for r in aligned),len(aligned))
    table=dict(runs=runs,items=items,aligned=aligned,**total(runs,items))
    for k,g in table.items():
        for j in range(0,len(g),432):output(f"wordfront_{k}_{1+j//432:03d}.csv",g[j:j+432])
        assert g==list(rows(k,"wordfront"))
    verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
