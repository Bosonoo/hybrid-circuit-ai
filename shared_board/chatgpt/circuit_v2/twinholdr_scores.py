"""TWINHOLDR numerical evidence from verified reversed fits."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import twinholdr_run as r
from twinholdr_run import c,w,base
from test_twinholdr_public import grade
from broadsheet_scores import report,H


def sig(p):return report.FILES[p.as_posix()]


def collect():
    t=defaultdict(list)
    earlier=base.old.cell.old.panel()+base.old.cell.new()+list(base.cases.cards())
    fresh=list(c.tests())
    for i in (1,2,3):
        p=r.site(Path(),i)
        if not(H/p/"repeat.json").is_file():continue
        left,right=[report.read(p/(u+".json"))for u in ("fit","repeat")]
        v=left["proof"]
        assert v==right["proof"] and v["seed"]==i and v["scripts"]==r.scripts()
        prev=base.site(Path(),i)
        before=report.read(prev/"fit.json")["proof"]
        assert sig(prev/"fit.json")==v["parent"] and before["schedule"]==v["schedule"]
        assert v["prior"]==r.code(earlier) and v["panel"]==c.sig(fresh)
        answers={}
        for m in c.METHODS:
            for a in c.READERS:
                tag=m+"_"+a
                z=v["runs"][tag]
                doc=p/(tag+".json")
                q=report.read(doc)
                assert sig(doc)==z["record"]and w.digest(H/p/(tag+".f32"))==z["after"]
                for j,loss,norm in q["steps"]:t["steps"].append(dict(seed=i,name=tag,j=j,loss=loss,norm=norm))
                info=v["inputs"][m]
                t["fits"].append(dict(seed=i,course=m,arm=a,**z,steps=len(q["steps"]),batch=64,rate=.003,
                    fit=sig(p/"fit.json"),repeat=sig(p/"repeat.json"),scripts=w.stamp(v["scripts"]),
                    practice=info["data"],words=info["words"],total=info["total"],seconds=left["times"][tag],
                    repeated=right["times"][tag],**{k:v[k]for k in ("parent","schedule","changed","screen","targets","panel")}))
                answers[tag]=q["winners"]
                assert len(q["winners"])==len(q["prob"])==len(earlier)+len(fresh)
                for y,s in zip(q["winners"],q["prob"]):
                    assert abs(sum(s)-1)<1.e-5 and min(s)>=0 and s[y]>=max(s)-1.e-7
        for j,(panel,g,y,line,_)in enumerate(earlier+fresh):
            t["cases"].append(dict(seed=i,j=j,panel=panel,group=g,label=y,prompt=c.sig(line)[:24],
                **{a:v[j]for a,v in answers.items()}))
    grade(t)
    return t


def emit():
    t=collect()
    for k,rows in t.items():
        for j in range(0,len(rows),5200):
            report.output("twinholdr_%s_%03d.csv"%(k,1+j//5200),rows[j:j+5200])
    print("TWINHOLDR",len(t["fits"]),[v for v in t["marks"]if v["arm"]=="pair"])


if __name__=="__main__":emit()
