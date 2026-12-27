"""LOANWORD. Recompute settings, old identifiers, and all read and support scores."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loanword_measure import fit,scripts,models,pin,read,sha,c,output,rows
import loanword_counts as audit


def report(home):
    studies=dict(runs=[],steps=[],fits=[],items=[])
    for i in (1,2,3):
        base,stub,_,meta=fit.parent(home,i)
        assert c.exposure(i)==fit.BUDGET[i-1]
        for a in c.ARMS:
            d=fit.path(home,i,a)
            floor,gate,source=models(home,i,a,base,stub)
            x,y=[read(d/(name+".json"))for name in ("exam","repeat")]
            p=x["proof"]
            assert p==y["proof"]and pin(p)==x["stamp"]==y["stamp"]
            assert p["cfg"]==source and p["scripts"]==scripts()
            if a in c.FIT:
                _,init,end=fit.load(home,i,a,base)
                cfg=end["cfg"]
                assert cfg["credit"]==.25*int(a!="broad")and cfg["scale"]==2
                assert init["log"]==end["log"][:110]and end["replay"]==10
                steps=[]
                for z in end["log"]:
                    j=z["j"]
                    assert z["batch"]==pin(c.practice(i,j)[c.FIT.index(a)])
                    scaled=lambda key:round(1.e8*z[key])
                    steps.append(dict(seed=i,arm=a,step=j,model=z.get("model","none"),
                        optimizer=z.get("optimizer","none"),sample=z["batch"],batch=z["n"],majority=z["selected"],
                        **{key:scaled(key)for key in ("direct","drift","idle","loss","grad","link")}))
                studies["steps"].extend(steps)
                studies["fits"].append(dict(seed=i,arm=a,practice=cfg["text"],taught=int(a!="broad"),
                        cfg=pin(cfg),code=pin(cfg["code"]),coeff=cfg["trained"],model=source["active"],
                        live=fit.BUDGET[i-1][0],padded=fit.BUDGET[i-1][1],trace=pin(steps),replay=end["replay"],
                        step100=init["mark"]["file"],final=end["mark"]["file"],start=cfg["floor"],
                        ms=round(end["seconds"]*1000),pre_ms=round(init["seconds"]*1000)))
            for name,arm,domains in (("keep","vary",c.names.SETS),("blend","blend_vary",c.base.SETS)):
                if a==name:
                    key="nameplate"if name=="keep"else"pinstripe"
                    truth=[r for r in rows("timing",key)if r["seed"]==i and r["arm"]==arm]
                    assert len(truth)==len(domains)
                    for r in truth:
                        assert p["series"][r["dataset"]]==[r["answers"],r["series"]]
            data=[dict(seed=i,arm=a,**z)for z in p["items"]]
            studies["items"].extend(data)
            studies["runs"].append(dict(**source,items=pin(data),exam=x["stamp"],replay=sha(d/"repeat.json"),
                        evidence=pin(p["series"]),ms=round(x["seconds"]*1000),reverse=round(y["seconds"]*1000)))
    studies.update(audit.total(**studies))
    for k,v in studies.items():
        for j in range(0,len(v),384):output(f"loanword_{k}_{j//384+1:03d}.csv",v[j:j+384])
    audit.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
