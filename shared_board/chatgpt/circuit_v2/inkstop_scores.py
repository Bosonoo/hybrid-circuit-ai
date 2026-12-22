"""INKSTOP. Match each chosen source and counterfactual to its earlier evidence."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import inkstop_run as r
from inkstop_run import p,t,read,digest,signature,CHUNKS,PARENTS,ARMS


def get(p):
    return report.read(p.relative_to(report.DATA))


def inspect(table,h,a,i):
    tag=dict(actor=a,seed=i)
    q=r.folder(h,a,i)
    if not (q/"settings.json").exists():
        return
    cfg=get(q/"settings.json")
    assert cfg==r.spec(h,a,i,get)
    table["setup"].append(dict(**{k:v for k,v in cfg.items() if k!="code"},
          record=digest(q/"settings.json"),parts=signature(cfg["code"])))
    table["code"].extend(dict(**tag,module=k,sha256=v) for k,v in cfg["code"].items())
    parts=[]
    for key in CHUNKS:
        path=q/(key+".json")
        if not path.is_file():
            continue
        base=p.folder(h,a,i)/(key+".json")
        part=get(path)
        assert part["parent"]==digest(base) and part["config"]==signature(cfg)
        assert get(base)["proof"]==digest(base.with_suffix(".private"))
        old=read(base.with_suffix(".private"))
        assert len(part["rows"])==(72 if key.startswith(("test","extra")) else 96)
        parts.append(part)
        used=set()
        for z in part["rows"]:
            prompt=z["role"]+str(z["source"]) if z["panel"]=="conflict" else z["version"]+"_"+z["role"]
            j=z["j"]
            assert j in range(12) and (prompt,j) not in used
            used.add((prompt,j))
            rec=old[prompt]
            assert z["query"]==rec["stimulus"][j] and z["choice"]==rec["signals"]["ordered"][j]
            assert z["contact"]==rec["actions"]["ordered"][j]
            assert z["back"]==int(z["level"]<=0. or z["release"]>0.)
            assert z["elect"]==z["return" if z["back"] else "finish"]
            assert z["reverse"]==z["finish" if z["back"] else "return"]
            for x in ("return","direct","draft","granted"):
                assert z[x]["text"]==signature(rec["output"]["ordered" if x=="return" else x][j])
            table["choices"].append(dict(**tag,**{k:v for k,v in z.items() if k not in ARMS}))
            address={k:z[k] for k in ("panel","version","role","source","draw","j")}
            for arm in ARMS:
                table["trials"].append(dict(**tag,**address,arm=arm,**z[arm]))
        table["files"].append(dict(**tag,chunk=key,count=len(used),record=digest(path),parent=part["parent"]))
    if not (q/"result.json").is_file():
        return
    final=get(q/"result.json")
    assert len(parts)==len(CHUNKS) and final==r.finish(cfg,parts)
    restored=int((q/"restart.json").is_file())
    if restored:
        assert get(q/"restart.json")==r.receipt(q,final,parts)
    for key in ("marks","groups","gates"):
        table[key].extend(dict(**tag,**z,restored=restored) for z in final[key])
    table["outcomes"].append(dict(**tag,restored=restored,minimum=final["minimum"],idle=final["idle"],
             passed=restored*final["passed"],proof=final["records"],file=digest(q/"result.json")))


def emit():
    table=defaultdict(list)
    for i in range(1,4):
        for a in PARENTS:
            inspect(table,report.DATA,a,i)
    for k,rows in table.items():
        for j in range(0,len(rows),1800):
            file="inkstop_"+k+"_%02d.csv"%(j//1800+1)
            report.output(file,rows[j:j+1800])
            assert (report.HERE/"metrics"/file).stat().st_size<950000
    print("INKSTOP",len(table["setup"]),len(table["choices"]),len(table["outcomes"]))


if __name__=="__main__":
    emit()
