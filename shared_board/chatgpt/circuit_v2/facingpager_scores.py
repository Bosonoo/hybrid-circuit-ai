"""Check the revised learner and matched drafts. Only derived counts, signals and hashes."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import facingpager_final as final
from facingpager_run import (folder,config,digest,signature,previous,run,fit_gate,verify,receipt,
    PARENTS,ORDER,ASK,HELD,DEV,SEED,task)


def inspect(h,a,i,get,data):
    p=folder(h,a,i)
    if not (p/"settings.json").exists():
        return
    cfg=get(p/"settings.json")
    original=run.folder(h,a,i)
    assert config(h,a,i,get)==cfg
    seal=digest(p/"settings.json")
    exists=lambda f:(p/(f+".json")).is_file()
    ready=exists("result")
    rerun=exists("restart")
    assert not rerun or ready
    account=""
    if exists("account"):
        assert get(p/"account.json")==dict(implementation=digest(Path(final.__file__)),settings=seal)
        account=digest(p/"account.json")
    assert not ready or account
    key=dict(writer=a,seed=i,complete=int(ready),replayed=int(rerun))
    data["settings"].append(dict(**key,settings=seal,account=account,code=signature(cfg["code"]),
        **{k:v for k,v in cfg.items() if k not in ("seed","actor","levels","code")}))
    initial,prior=previous(original,cfg,get)
    lessons={}
    outcomes=[]
    fit=""
    for ordinal,order in enumerate(ORDER):
        panel,d,kind=order
        if panel in HELD and not fit:
            if not exists("fit"):
                assert not ready
                return
            gates=fit_gate(initial,prior,lessons,i)
            assert get(p/"fit.json")==dict(setup=seal,fit=gates)
            fit=digest(p/"fit.json")
            for name,row in gates["exposure"].items():
                data["extra"].append(dict(**key,rule=name,fit=fit,base=gates["base"],**row))
        f=run.destination(p,order)
        if not f.is_file():
            assert not ready
            return
        t=verify(p,order,seal,fit,get)
        dat=get(f)
        labels=dict(**key,panel=panel,draw=d,kind=kind)
        data["receipts"].append(dict(**labels,source=digest(f),seconds=dat["seconds"],proof=dat["proof"],
              ordinal=ordinal,context=t.get("seal",t.get("proof")),answer=t.get("decision",t.get("answers"))))
        if panel in DEV:
            lessons[order]=t
            for y in t["samples"]:
                data["lessons"].append(dict(**labels,pre=signature(y["pre"]),**{k:v for k,v in y.items() if k!="pre"}))
            continue
        outcomes.extend(t["rows"])
        for trial in t["rows"]:
            r=trial["row"]
            data["histories"].append(dict(**key,**r))
            for name,item in trial["scores"].items():
                data["responses"].append(dict(**labels,j=r["j"],route=name,**item))
    if not ready:
        return
    result=get(p/"result.json")
    assert result==final.report(p,outcomes)
    if rerun:
        assert get(p/"restart.json")==receipt(p)
    data["results"].append(dict(**key,source=digest(p/"result.json"),
        gain=result["gain"],advantage=result["advantage"],passed=result["passed"],proof=result["proof"]))
    data["old"].extend(dict(**key,**u) for u in result["old"])
    data["pairs"].extend(dict(**key,**u) for u in result["pairs"])
    for u in result["assessments"]:
        data["original" if u["kind"] in task.QUOTE else "fresh"].append(dict(**key,**u))


def emit():
    assert not sys.flags.optimize
    h=report.DATA
    data=defaultdict(list)
    for i in (1,2,3):
        for a in PARENTS:
            inspect(h,a,i,lambda p:report.read(p.relative_to(h)),data)
    for k,rows in data.items():
        step=550 if k=="histories" else 1600
        for j in range(0,len(rows),step):
            name="facingpager_"+k+"_%02d.csv"%(j//step+1)
            report.output(name,rows[j:j+step])
            assert (report.HERE/"metrics"/name).stat().st_size<940000
    print("FACINGPAGER",len(data["settings"]),len(data["histories"]),len(data["results"]))


if __name__=="__main__":
    emit()
