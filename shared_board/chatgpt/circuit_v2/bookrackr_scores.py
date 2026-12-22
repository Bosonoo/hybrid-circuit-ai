"""BOOKRACKR. Audit learned selection, synthetic conflicts and actual authors independently."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import bookrackr_run as r
from bookrackr_run import (read,signature,digest,t,fit,PARENTS,metrics)


def get(p):
    return report.read(p.relative_to(report.DATA))


def settings(table,kind,source,cfg):
    files=cfg.get("files",cfg.get("code"))
    table["setup"].append(dict(actor=cfg["actor"],seed=cfg["seed"],stage=kind,settings=signature(cfg),
          recorded=digest(source/"settings.json"),parts=signature(files),protocol=r.revision.lock(),
          params=3*fit.cell.WIDTH,rate=t.DECAY,cost=t.RIDGE,practice=len(t.practice()),
          version=cfg["torch"],parent=cfg["reader"] if kind=="fit" else cfg["learned"]))
    table["code"].extend(dict(actor=cfg["actor"],seed=cfg["seed"],stage=kind,part=k,sha256=v)
                          for k,v in files.items())


def inspect(table,h,a,i):
    tag=dict(actor=a,seed=i)
    p=fit.folder(h,a,i)
    if not (p/"settings.json").is_file():
        return
    cfg=fit.settings(h,a,i,get)
    assert get(p/"settings.json")==cfg
    settings(table,"fit",p,cfg)
    if not (p/"result.json").is_file():
        return
    result=fit.reference(p,cfg,get)
    restored=int((p/"restart.json").is_file())
    if restored:
        assert get(p/"restart.json")==fit.proof(p,result)
    for key in t.FITS:
        table["routing"].append(dict(**tag,arm=key,**result["total"][key],correct=result["practice"][key],
          n=len(t.practice()),inputs=result["codes"],weights=result["weights"],
          source=digest(p/"result.json"),restored=restored))
    table["cases"].extend(dict(**tag,**row) for row in result["checks"])
    for key in t.FITS:
        table["routing_new"].append(dict(**tag,arm=key,**result["new"][key],correct=result["practice"][key],
          n=len(t.practice()),inputs=result["codes"],weights=result["weights"],
          source=digest(p/"result.json"),restored=restored))
    table["cases_new"].extend(dict(**tag,**row) for row in result["extra"])
    q=r.folder(h,a,i)
    if not (q/"settings.json").is_file():
        return
    spec=r.settings(h,a,i,get)
    assert spec==get(q/"settings.json")
    settings(table,"reply",q,spec)
    blocks=[]
    for key in r.CHUNKS:
        src=q/(key+".json")
        if not src.exists():
            continue
        part=get(src)
        assert digest(src.with_suffix(".private"))==part["proof"]
        data=read(src.with_suffix(".private"))
        assert part["rows"]==r.verify(h,a,i,key,data,get)
        blocks.append(part)
        for prompt,x in data.items():
            if prompt=="older":
                continue
            table["receipts"].append(dict(**tag,chunk=key,prompt=prompt,
                exact=sum(z["exact"] for z in x["screen"].values()),
                count=len(x["screen"]),ink=signature(x["screen"]),
                receipt=part["proof"],sources=signature(x["actions"]),bodies=signature(x["bodies"]),
                record=digest(src)))
        if key.startswith("extra"):
            table["conflict_new"].extend(dict(**tag,**z) for z in part["rows"])
            table["paired_new"].extend(dict(**tag,**z) for z in metrics.matched(part["rows"]))
        elif key.startswith("test"):
            table["conflict"].extend(dict(**tag,**z) for z in part["rows"])
            table["paired"].extend(dict(**tag,**z) for z in metrics.matched(part["rows"]))
        else:
            table["actual"].extend(dict(**tag,**z) for z in part["rows"])
            table["groups"].extend(dict(**tag,**z) for z in metrics.grouped(part["rows"]))
    end=q/"result.json"
    if not end.is_file():
        return
    assert len(blocks)==len(r.CHUNKS)
    final=get(end)
    assert final==r.finish(blocks,spec,result,get(r.previous.folder(h,a,i)/"result.json"),
                    get(r.previous.fit.folder(h,a,i)/"result.json"))
    restored=int((q/"restart.json").is_file())
    if restored:
        assert get(q/"restart.json")==r.proof(q,final)
    table["verdict"].append(dict(**tag,**final["gate"],restored=restored,
         **{"extra_"+k:x for k,x in final["additional"].items()},
         **{"over_"+k:x for k,x in final["difference"].items()},
         invalid_response_binding=1,passed=0,result=digest(end),records=final["records"]))
    for k in ("contrasts","replies","unseen"):
        table[k].extend(dict(**tag,**z,restored=restored) for z in final[k])


def emit():
    tables=defaultdict(list)
    for i in (1,2,3):
        for a in PARENTS:
            inspect(tables,report.DATA,a,i)
    for k,rows in tables.items():
        n=1800
        for j in range(0,len(rows),n):
            file=("bookrackr_" if k in ("setup","code","routing","routing_new","cases","cases_new") else "bookrackr_invalid_")+k+"_%02d.csv"%(j//n+1)
            report.output(file,rows[j:j+n])
            assert (report.HERE/"metrics"/file).stat().st_size<950000
    print("BOOKRACKR",len(tables["routing"]),len(tables["actual"]),len(tables["verdict"]))


if __name__=="__main__":
    emit()
