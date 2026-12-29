"""Release decisions, margins, controls and proof along with every retained failure."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import callboard_run as run
import callboard_counts as summary
from callboard_run import (PHASES,READERS,CUTS,lab,folder,setup,file,pin,sha,code)
from report import output


def export(h,i,c,rev):
    d=folder(h,i)
    ref=run.verified(h,i,c)
    x,y=[lab.sealed(d/(s+".json"))for s in (c,rev)]
    assert x==y
    cfg=x["proof"]["cfg"]
    assert cfg["code"]==code()and cfg["source"]==ref["digest"]and cfg["course"]==c and cfg["seed"]==i
    assert cfg["writer"]==ref["proof"]["cfg"]["actor"]and cfg["package"]==ref["proof"]["cfg"]["package"]
    for a in READERS:
        net,rec=run.fit.load(h,i,a)
        assert run.fingerprint(net.state_dict())==cfg["heads"][a]
    stamp=dict(seed=i,course=c)
    items=[];cuts=[];votes=[];cost=[]
    for j in range(24):
        a,b=[lab.sealed(file(d,c,j,other))for other in (False,True)]
        assert a["proof"]==b["proof"]and a["proof"]["cfg"]==pin(cfg)
        assert a["digest"]==x["proof"]["parts"][j]
        g=a["proof"]["result"]
        old=run.branches(h,i,c,j,ref["proof"])
        assert g["j"]==j and g["start"]==old["start"]and g["source"]==pin(old)
        cost.append((a["ms"],b["ms"]))
        for k,(z,previous)in enumerate(zip(g["items"],old["branches"],strict=True)):
            run.compare(z,previous)
            tag=dict(**stamp,j=j,family=summary.STYLES[k//4],n=k%4,trial=pin(z))
            assert set(z["results"])==set(CUTS)
            assert set(z["readers"])=={"live","alone"}
            items.append(dict(**tag,request=previous["reply"]["query"],before=g["start"],command=z["order"],
                **{a:z[a]for a in ("volts","input","memory","drive","features","a","b")}))
            for mode in CUTS:
                row=z["results"][mode]
                cuts.append(dict(**tag,arm=mode,raw=int(row["attempt"]!=3),first=int(row["emit"]!=3),
                     branch=row["branch"],invalid=row["illegal"],gap=row["gap"],tie=row["tie"],scores=row["stamp"]))
            for ctx in ("live","alone"):
                for arm in READERS:votes.append(dict(**tag,arm=arm,context=ctx,**z["readers"][ctx][arm]))
    out=dict(items=items,contacts=cuts,decisions=votes)
    record=dict(**stamp,actor=cfg["writer"],package=cfg["package"],basis=cfg["basis"],script=pin(cfg["code"]),
            source=ref["digest"],readers=pin(cfg["heads"]),receipt=x["digest"],exam=sha(d/(c+".json")),
            repeat=sha(d/(rev+".json")),exam_ms=sum(v[0]for v in cost),repeat_ms=sum(v[1]for v in cost),
            **{k:pin(q)for k,q in out.items()})
    return dict(runs=[record],**out)


def emit(h):
    setup()
    assert CUTS==summary.CUTS and READERS==summary.READERS
    tables={k:[]for k in summary.RAW}
    for i in (1,2,3):
        for rev,(c,again)in PHASES.items():
            if not again or not (h/"v2callboard29"/str(i)/(rev+".json")).is_file():continue
            for k,rows in export(h,i,c,rev).items():tables[k].extend(rows)
    tables.update(summary.total(tables))
    for k,rows in tables.items():
        for j in range(0,len(rows),576):output(f"callboard_{k}_{j//576+1:03d}.csv",rows[j:j+576])
        assert rows==list(summary.rows(k,"callboard"))
    summary.verify()


if __name__=="__main__":emit(Path(sys.argv[1]))
