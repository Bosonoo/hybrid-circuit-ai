"""WORDLENS aggregates and anonymised per-reply evidence. Partial panels are retained."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wordlens_run as r
from wordlens_run import b,lens,signature,digest,PARENTS,read,CHUNKS
import report


def get(p):
    return report.read(p.relative_to(report.DATA))


def inspect(t,h,a,i):
    q=r.folder(h,a,i)
    if not (q/"settings.json").exists():
        return
    cfg=get(q/"settings.json")
    assert cfg==r.spec(h,a,i,get)
    tag=dict(actor=a,seed=i)
    t["settings"].append(dict(**{k:v for k,v in cfg.items() if k!="code"},
            provenance=signature(cfg["code"]),record=digest(q/"settings.json")))
    t["code"].extend(dict(**tag,module=k,sha256=v) for k,v in cfg["code"].items())
    parts=[]
    for key in CHUNKS:
        path=q/(key+".json")
        if not path.exists():
            continue
        data=get(path)
        src=r.controls(a,i).folder(h,a,i)/(key+".json")
        assert data["source"]==digest(src) and data["chunk"]==key and data["settings"]==signature(cfg)
        assert digest(src.with_suffix(".private"))==get(src)["proof"]
        old=read(src.with_suffix(".private"))
        keys=set()
        for z in data["rows"]:
            j=z["j"]
            label=z["role"]+str(z["source"]) if z["panel"]=="conflict" else z["mode"]+"_"+z["role"]
            prior=old[label]
            assert (label,j) not in keys and j in range(12)
            keys.add((label,j))
            origin=("draft","request")[z["source"]]
            assert z["blend"]["output"]==signature(prior["output"]["granted"][j])
            assert z["blend"]["state"]==prior["bodies"][origin]
            assert z["blend"]["output"]==signature(prior["output"][origin][j])
            assert z["strongest"]<=z["retained"]<=z["visible"] and z["stopword"]<=z["width"]
            assert z["winner_end"]["row"]==z["winner"]["row"]==z["best"]
            assert z["marked_end"]["row"]==z["marked"]["row"]
            if not z["retained"]:
                assert z["marked"]["row"]==z["wrong_end"]["row"]==-1
            for arm in lens.ARMS:
                if z[arm]["row"]<0:
                    ref="blend_end" if arm.endswith("_end") else "blend"
                    assert z[arm]["output"]==z[ref]["output"]
                assert z[arm]["correct"]<=z[arm]["ended"]
            common={k:v for k,v in z.items() if k not in lens.ARMS}
            t["evidence"].append(dict(**tag,**common))
            where={k:z[k] for k in ("mode","panel","draw","role","source","j")}
            t["trials"].extend(dict(**tag,**where,arm=k,**z[k]) for k in lens.ARMS)
        assert len(keys)==(72 if key.startswith(("test","extra")) else 96)
        t["proof"].append(dict(**tag,chunk=key,record=digest(path),linked=data["source"],
            n=len(keys),stimulus=signature([z["blend"] for z in data["rows"]])))
        parts.append(data)
    if not (q/"result.json").exists():
        return
    assert len(parts)==len(CHUNKS)
    final=get(q/"result.json")
    assert final==r.result(cfg,parts)
    again=int((q/"restart.json").is_file())
    if again:
        assert get(q/"restart.json")==r.proof(q,final,parts)
    for k in ("marks","decision"):
        t[k].extend(dict(**tag,**line,restored=again,result=digest(q/"result.json"))
                    for line in final[k])


def emit():
    t=defaultdict(list)
    for i in (1,2,3):
        for a in PARENTS:
            inspect(t,report.DATA,a,i)
    for key,rows in t.items():
        for j in range(0,len(rows),1800):
            name="wordlens_"+key+"_%02d.csv"%(j//1800+1)
            report.output(name,rows[j:j+1800])
            assert (report.HERE/"metrics"/name).stat().st_size<950000
    print("WORDLENS",len(t["settings"]),len(t["evidence"]),len(t["decision"]))


if __name__=="__main__":
    emit()
