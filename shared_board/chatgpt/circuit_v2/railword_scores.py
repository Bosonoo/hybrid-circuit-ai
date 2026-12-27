"""Regenerate numeric results from exact frozen writer returns. No PyTorch."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import railword_cases as x
from crosstown_scores import p,report,sha,code,read,stamp


def emit():
    tables=defaultdict(list)
    for i in (1,2,3):
        for a in p.ALLOW:
            d=report.DATA/f"v2railword{i}"/a
            if not (d/"repeat.json").is_file():continue
            ex,rp=d/"exam.json",d/"repeat.json"
            res=read(ex)["proof"]
            assert res==read(rp)["proof"]
            exam,repeat=sha(ex),sha(rp)
            code(res["code"])
            start=report.DATA/f"v2crosstown_eval{i}"/a
            origin=read(start/"routes_exam.json")
            assert origin==read(start/"routes_repeat.json")
            assert sha(start/"routes_exam.json")==res["original"]
            assert res["ref"]==origin["ref"] and res["ref"]["n"]==32000
            tag=dict(seed=i,arm=a)
            together=True
            base=None
            for index,m in enumerate(x.MODES):
                z=res["results"][m]
                row,stats,success,fixed=x.examiner(z["codes"],res["letters"],m)
                assert row==z["marks"]and stats==z["stats"]
                if index==0:base=success
                if index<4:
                    orig=origin["panels"][str(index)]
                    assert orig["reply"]==z["codes"][2]
                    for name in ("complete","raw","chosen","ties","premature"):
                        assert row[2][name]==orig["score"][name]
                    together=together and bool(stats["gate"])
                shift=sum(b and not j for b,j in zip(base,success,strict=True))
                repair=sum(j and not b for b,j in zip(base,success,strict=True))
                tables["mapping"].append(dict(**tag,variant=m,**stats,repaired=repair,spoiled=shift,
                                              input=z["input"],output=stamp(z["codes"])))
                for r in row:tables["panels"].append(dict(**tag,variant=m,**r))
                # One examiner index per stimulus. -1 means invalid (including no end).
                # Each row is in the published synthetic deck order.
                tables["cells"].append(dict(**tag,variant=m,**{"p"+str(j):" ".join(str(fixed[s,k])for s,k,_ in part)
                                                               for j,part in enumerate(x.DECK)}))
            tables["writers"].append(dict(**tag,whole=res["ref"]["whole"],passed=int(together),ticks=res["ticks"],
                      original=res["original"],exam=exam,repeat=repeat,code=stamp(res["code"])))
    for name,rows in tables.items():
        for j in range(0,len(rows),500):
            report.output(f"railword_{name}_{j//500+1:03d}.csv",rows[j:j+500])
    print("RAILWORD",len(tables["writers"]),"writers",sum(r["passed"]for r in tables["writers"]),"passed")


if __name__=="__main__":emit()
