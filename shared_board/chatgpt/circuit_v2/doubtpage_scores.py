"""DOUBTPAGE. Score actual visits, separately mark the fixed-route comparisons."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import doubtpage_run as r
from doubtpage_run import desk,base,task,read,signature,digest,PARENTS


def get(p):
    return report.read(p.relative_to(report.DATA))


def inspect(table,h,a,i):
    q=r.folder(h,a,i)
    if not (q/"settings.json").exists():
        return
    cfg=get(q/"settings.json")
    assert cfg==r.spec(h,a,i,get)
    tag=dict(actor=a,seed=i)
    table["settings"].append(dict(**{k:v for k,v in cfg.items() if k!="code"},
        record=digest(q/"settings.json"),sources=signature(cfg["code"])))
    table["code"].extend(dict(**tag,module=k,sha256=v) for k,v in cfg["code"].items())
    panels=[]
    for v in task.PANEL:
        for d in task.ROWS:
            path=q/(v+str(d)+".json")
            if not path.exists():
                continue
            block=get(path)
            assert len(block["rows"])==12 and block["setup"]==signature(cfg)
            panels.append(block)
            for j,z in enumerate(block["rows"]):
                assert (v,d,j)==(z["panel"],z["draw"],z["j"])
                old=desk.folder(h,a,i)/(base.token(v,d,j)+".json")
                original=get(old)
                assert z["source"]==digest(old)
                assert original["text"]==digest(old.with_suffix(".private"))
                actual=read(old.with_suffix(".private"))
                x=original["result"]
                assert z["prediction"]==signature(actual["deny"]["text"])
                assert z["actual"]==signature(actual["own"]["text"])
                assert z["measured_harm"]==x["hurt"] and z["measured_gain"]==x["gain"]
                assert z["proposed"]==z["modes"]["normal_self"]["tap"]==x["asks"]
                assert z["blocked"]==x["denied"] and z["correct"]==x["ordinary"]
                assert z["deviation"]<=r.TOL
                assert z["high"]==int(z["peak"]>=r.HIGH)
                assert set(z["modes"])=={k for k,_,_ in r.grid()}
                table["cases"].append(dict(**tag,**{k:v for k,v in z.items() if k!="modes"}))
                for k,y in z["modes"].items():
                    assert int(y["drive"]>0.)==y["tap"]
                    table["modes"].append(dict(**tag,panel=v,draw=d,j=j,arm=k,**y))
    if not (q/"result.json").exists():
        return
    result=get(q/"result.json")
    assert len(panels)==4 and result==r.finish(cfg,panels)
    restored=int((q/"restart.json").is_file())
    if restored:
        assert get(q/"restart.json")==r.proof(q,result)
    for k in ("by_mode","summary","pairs"):
        table[k].extend(dict(**tag,**z,restored=restored) for z in result[k])
    table["gate"].append(dict(**tag,**result["gate"],restored=restored,
              source=digest(q/"result.json"),proof=result["records"]))


def emit():
    table=defaultdict(list)
    for i in (1,2,3):
        for a in PARENTS:
            inspect(table,report.DATA,a,i)
    for k,rows in table.items():
        width=640 if k=="cases" else 1800
        for j in range(0,len(rows),width):
            file="doubtpage_"+k+"_%02d.csv"%(j//width+1)
            report.output(file,rows[j:j+width])
            assert (report.HERE/"metrics"/file).stat().st_size<950000
    print("DOUBTPAGE",len(table["settings"]),len(table["cases"]),len(table["gate"]))


if __name__=="__main__":
    emit()
