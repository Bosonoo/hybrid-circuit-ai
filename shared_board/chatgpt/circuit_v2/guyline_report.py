"""GUYLINE. Verify CPU proofs, original controls and all twelve learning transcripts."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from guyline_run import (ALL,CHECKS,TRIALS,VARIANTS,place,fit,code,training,read,sha,pin,rows,
    original,test,prior,aligned,fingerprint,check_prior)
from guyline_counts import RECORD,total,verify
from report import output


def report(h):
    fit.setup()
    table={k:[]for k in ("runs",*RECORD,"fits","steps")}
    for i in (1,2,3):
        d=place(h,i)
        if not (d/"repeat.json").is_file():continue
        x,y=[read(d/(p+".json"))for p in ("exam","repeat")]
        z=x["proof"]
        assert z==y["proof"]and pin(z)==x["stamp"]==y["stamp"]
        cfg=z["cfg"]
        assert cfg["seed"]==i and cfg["code"]==code()
        stamp,one=prior(h,i,original,"wordfront")
        exam,two=prior(h,i,test,"widespan")
        assert cfg["previous"]==stamp and cfg["other"]==exam
        aligned(z["arms"]["initial"],one,two)
        key,prior_results=check_prior(h,i)
        assert key==cfg["baseline"]
        for a,b in (("initial","initial"),("plain","sharedwide")):
            source=prior_results[b]
            target=z["arms"][a]
            for label in ("earlier","tests","model"):assert source[label]==target[label]
            for u,v in zip(source["shared"],target["shared"],strict=True):
                for k in u:
                    if k!="cases":assert v[k]==u[k]
                    else:assert all(v[k][name]==data for name,data in u[k].items())
        core,_=original.reader.learn.load(h,i,original.RULE,"cpu")
        assert cfg["source"]["reader"]==fingerprint(core.state_dict())
        for a in ALL:
            result=z["arms"][a]
            k=dict(seed=i,arm=a)
            if a=="initial":assert result["model"]==cfg["links"][a]==cfg["source"]["reader"]
            else:
                author,proof=training.load(h,i,a,core)
                assert cfg["links"][a]==proof["mark"]["file"]
                assert result["model"]==fingerprint(author.state_dict())
                t=proof["cfg"]
                assert t["base"]==cfg["source"]
                pre=read(place(h,i,a)/"pre.json")
                table["fits"].append(dict(**k,**t["deck"],adjust=t["adjust"],lr=t["lr"],model=result["model"],
                    original=t["original"],practice=t["course"],frozen=t["frozen"],cfg=pin(t),
                    check100=pin(pre["mark"]),before=round(1000*pre["seconds"]),
                    fit_ms=round(1000*proof["seconds"]),replay=proof["replay"],fit=proof["mark"]["file"]))
                table["steps"].extend(dict(**k,**row)for row in proof["entries"])
            u=dict(earlier=[dict(**k,panel="prior",**row)for row in result["earlier"]],
                 general=[dict(**k,**row)for p in TRIALS for m in result["tests"][p]for row in m["data"]],
                 study=[dict(**k,**row,joint=row["internal"]*row["later"])for m in result["shared"]for p in CHECKS for row in m["cases"][p]["items"]],
                 purpose=[dict(row,**k,panel="form"+p+str(c))for m in result["shared"]
                          for (p,c),part in zip(VARIANTS,m["trials"],strict=True)for row in part["items"]])
            for tag,v in u.items():table[tag].extend(v)
            table["runs"].append(dict(**k,**{tag:pin(t)for tag,t in u.items()},exam=x["stamp"],
                repeat=sha(d/"repeat.json"),code=pin(cfg["code"]),model=result["model"],source=pin(cfg),
                exam_ms=round(x["seconds"]*1000),repeat_ms=round(y["seconds"]*1000)))
    table.update(total(*(table[k]for k in ("runs",*RECORD))))
    for k,g in table.items():
        for j in range(0,len(g),480):output(f"guyline_{k}_{j//480+1:03d}.csv",g[j:j+480])
        reread=list(rows(k,"guyline"))
        if k in ("fits","steps"):
            # Only sampled steps have gradient and restart witnesses. The
            # common CSV reader retains non-integral measurements as strings.
            def stored(record):
                return {t:str(v)for t,v in record.items()if v!=""}
            assert list(map(stored,g))==list(map(stored,reread)),k
        else:assert g==reread,k
    verify()


if __name__=="__main__":report(Path(sys.argv[1]))
