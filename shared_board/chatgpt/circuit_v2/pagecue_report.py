"""PAGECUE. Keep earlier and new receipts separate, including first stops before and after the relay."""
from pathlib import Path
from unittest.mock import patch
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pagecue_run as study
from pagecue_run import ARMS,FORMS,PANEL,read,sha,pin,rows
import yardarm_report as old
from yardarm_report import Lexicon,output
import pagecue_counts as public


def observed(r,n):
    a=r["output"]
    return dict(original_stop=int(a["solo"][n][0]==3),proposed_stop=int(a["attempt"][n][0]==3),
                permitted_stop=int(a["tape"]["ids"][n][0]==3),route=a["routes"][n][0],mode=a["choice"][n],
                action=pin(a["attempt"][n]),lexical=pin(a["lexical"][n]))


def source(i,op):
    d=op["data"]
    result=[]
    for k in range(48,96):
        block,n=divmod(k,12)
        for s in PANEL:
            for a in ("forward","both"):
                for b in FORMS:
                    r=d[str(block)][s][a]["choices"][b]
                    result.append(dict(seed=i,j=k,panel=s,arm=a,branch=b,**observed(r,n)))
    return result


def scale(i,z,h):
    with patch.object(old,"ARMS",ARMS):
        items=old.rows_for(i,z,Lexicon(h,i))
    for q in items:
        k,n=divmod(q["j"],12)
        w=z["data"][str(k)][q["panel"]][q["arm"]]
        r=w["choices"][q["branch"]]
        earlier=w["earlier"][n]
        x,y=r["finals"][n]
        q.update(**observed(r,n),prior_final=max(v[3]for v in earlier),
           stories=x[0],notes=x[1],requested_norm=x[2],returned_norm=x[3],limited=x[4]//1000000,
           follow_final=y[3],measurements=pin((earlier,x,y)))
    return items


def report(h):
    runs=[];items=[];parents=[]
    for i in (1,2,3):
        d=study.place(h,i)
        if not (d/"repeat.json").is_file():continue
        x,y=[read(d/f"{b}.json")for b in ("exam","repeat")]
        z=x["proof"]
        assert z==y["proof"]and x["stamp"]==y["stamp"]==pin(z)
        cfg=z["cfg"]
        assert cfg["code"]==study.code()and cfg["deck"]==study.FIX and cfg["lesson"]==pin(study.prepare())
        ref=study.reference(h,i)
        assert cfg["seed"]==i and cfg["parent"]==pin(ref)and ref["cfg"]["model"]==cfg["model"]
        assert ref["cfg"]["policy"]["plain"]==cfg["policy"]and z["contacts"]==ref["practice"]
        stale=source(i,ref)
        current=scale(i,z,h)
        parents.extend(stale);items.extend(current)
        info=z["teaching"]
        norms={k:info["styles"][j]for j,k in enumerate(("story_norm","note_norm","common_norm"))}
        runs.append(dict(seed=i,code=pin(cfg["code"]),parent=cfg["parent"],model=cfg["model"],
              choice=cfg["policy"],lesson=cfg["lesson"],deck=cfg["deck"],engine=cfg["engine"],
              exam=x["stamp"],repeat=sha(d/"repeat.json"),earlier=pin(stale),records=pin(current),
              fit=pin(info),directions=info["paths"],states=info["states"],**norms,
              n=info["signals"],warm=z["warm"],teaching=info["calibration"],ticks=z["ticks"],
              peak=max(x["peak"],y["peak"]),temp=max(x["temp"],y["temp"]),
              exam_ms=round(x["seconds"]*1000),repeat_ms=round(y["seconds"]*1000)))
    table=dict(runs=runs,items=items,parents=parents,**public.total(runs,items,parents))
    for k,v in table.items():
        for j in range(0,len(v),864):output(f"pagecue_{k}_{j//864+1:03d}.csv",v[j:j+864])
        assert list(rows(k,"pagecue"))==v,k
    public.verify()


if __name__=="__main__":report(Path(sys.argv[1]))
