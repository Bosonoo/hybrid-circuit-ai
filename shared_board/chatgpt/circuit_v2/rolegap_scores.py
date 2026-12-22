"""ROLEGAP. Recount cases under all supplied questions, including the bare controls."""
from collections import defaultdict
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import rolegap_run as r
from rolegap_run import f,t,digest,signature,PARENTS


def get(p):
    return report.read(p.relative_to(report.DATA))


def inspect(table,h,a,i):
    q=r.folder(h,a,i)
    if not (q/"settings.json").is_file():
        return
    cfg=get(q/"settings.json")
    assert cfg==r.spec(h,a,i,get)
    table["settings"].append(dict(**{k:v for k,v in cfg.items() if k!="code"},
             hash_code=signature(cfg["code"]),record=digest(q/"settings.json")))
    tag=dict(actor=a,seed=i)
    table["code"].extend(dict(**tag,module=k,sha256=v) for k,v in cfg["code"].items())
    parts=[]
    for reader in t.ARMS:
        for suite in t.STUDY:
            name=reader+"_"+suite+".json"
            p=q/name
            if not p.exists():
                continue
            block=get(p)
            parent=f.folder(h,a,i)/name
            assert block["prior"]==digest(parent) and block["setup"]==signature(cfg)
            assert block["reader"]==reader and block["suite"]==suite
            ident=dict(**tag,reader=reader,suite=suite)
            keys=("j","side","what")
            old={tuple(x[k] for k in keys):x for x in get(parent)["data"]}
            for z in block["rows"]:
                if z["form"]=="original":
                    for col,earlier in (("copied","spelling"),("on_top","strongest"),
                                    ("person","name_top"),("seen","rendered")):
                        n=sum(old[z["j"],d,k][earlier]<<(2*j+d)
                              for j,k in enumerate(r.KEYS) for d in range(2))
                        assert n==z[col]
                table["items"].append(dict(**ident,**z))
            forms,out=r.table(block["rows"])
            table["mix"].extend(dict(**ident,**z) for z in forms)
            table["compare"].append(dict(**ident,**out,source=digest(p),raw=block["raw"]))
            parts.append(block)
    if (q/"result.json").exists():
        finished=get(q/"result.json")
        assert len(parts)==9 and finished==r.final(cfg,parts)
        restored=int((q/"restart.json").is_file())
        if restored:
            assert get(q/"restart.json")==r.proof(q,finished)
        table["proof"].append(dict(**tag,result=digest(q/"result.json"),
            records=finished["samples"],restored=restored))


def emit():
    table=defaultdict(list)
    for i in range(1,4):
        for a in PARENTS:
            inspect(table,report.DATA,a,i)
    for k,rows in table.items():
        for j in range(0,len(rows),2500):
            name="rolegap_"+k+"_%02d.csv"%(j//2500+1)
            report.output(name,rows[j:j+2500])
            assert (report.HERE/"metrics"/name).stat().st_size<950000
    print("ROLEGAP",len(table["settings"]),len(table["items"]),len(table["proof"]))


if __name__=="__main__":
    emit()
